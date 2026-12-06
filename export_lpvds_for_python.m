function export_lpvds_for_python(out_file, model_file)
% EXPORT_LPVDS_FOR_PYTHON  Save an LPV-DS + MATLAB reference results so the
% Python port (lpv_ds.py / compare_with_matlab.py) can be validated.
%
% Usage
%   1) After learning a DS in gui_lpvDS (button "Learn DS" with LPV-DS),
%      keep the GUI open and run:
%          export_lpvds_for_python('my_lpvds_ref.mat')
%      Without a folder in the name, the file is saved NEXT TO THIS SCRIPT (the Python project
%      folder), whatever MATLAB's current folder is. The full path is printed at the end.
%   2) Or from a saved model (save_lpvDS_to_Mat format), e.g.:
%          export_lpvds_for_python('unav_ref.mat', 'ds-opt/models/2D-U-Nav.mat')
%
% The output .mat (v7, readable by scipy) contains:
%   ds_gmm, A_k, b_k, att, P_opt, Data         -> the model
%   limits, grid_X, grid_Y, grid_U, grid_V     -> vector field on a 200x200 grid
%   x0_sim, x_sim (d x T x nb), dt, tol, i_max  -> trajectories from Simulation.m

if nargin < 1 || isempty(out_file), out_file = 'lpvds_matlab_ref.mat'; end
this_dir = fileparts(mfilename('fullpath'));
if isempty(fileparts(out_file))            % no folder given -> save next to this script
    out_file = fullfile(this_dir, out_file);
end
Data = []; P_opt = [];

if nargin >= 2 && ~isempty(model_file)
    % ---------------- From a saved model file -------------------------
    m      = load(model_file);
    ds_gmm = m.ds_gmm;  A_k = m.A_k;  b_k = m.b_k;  att = m.att(:);
    if isfield(m,'P_est'), P_opt = m.P_est; end
    x0_sim = m.x0_all;
    limits = [];
else
    % ---------------- From the open gui_lpvDS window ------------------
    hfig = findall(0, 'Type', 'figure', 'Tag', 'figure1');
    if isempty(hfig), error('gui_lpvDS window not found. Open the GUI and learn a DS first.'); end
    handles = guidata(hfig(1));
    if ~isfield(handles, 'ds_fun'), error('No DS learned yet: press "Learn DS" in the GUI first.'); end

    % Pull the EXACT parameters captured by the handle @(x) lpv_ds(x, ds_gmm, A_k, b_k)
    info = functions(handles.ds_fun);
    ws   = info.workspace{1};
    if ~isfield(ws, 'A_k')
        error('The learned DS is not an LPV-DS (did you use the SEDS button?).');
    end
    ds_gmm = ws.ds_gmm;  A_k = ws.A_k;  b_k = ws.b_k;
    att    = handles.att_g(:);
    Data   = handles.Data;
    limits = handles.limits;
    if isfield(handles, 'P_opt'), P_opt = handles.P_opt; end

    % Start points: beginning of each demonstration + a few extra points
    starts = Data(1:2, [1, find(sqrt(sum(diff(Data(1:2,:),1,2).^2,1)) > 0.2) + 1]);
    extra  = [limits(1)+0.1, limits(3)+0.1; limits(1)+0.1, limits(4)-0.1; ...
              limits(2)-0.1, limits(4)-0.1; mean(limits(1:2)), limits(3)+0.1]';
    x0_sim = [starts extra];
end

ds_fun = @(x) lpv_ds(x, ds_gmm, A_k, b_k);
d = size(A_k, 1);
if isempty(P_opt), P_opt = eye(d); end

% ---------------- Vector field on a grid (2D only) ---------------------
grid_X = []; grid_Y = []; grid_U = []; grid_V = [];
if d == 2
    if isempty(limits)
        limits = [min(x0_sim(1,:)) max(x0_sim(1,:)) min(x0_sim(2,:)) max(x0_sim(2,:))];
        pad = 0.2*max(diff(limits(1:2)), diff(limits(3:4)));
        limits = limits + [-pad pad -pad pad];
        limits(1) = min(limits(1), att(1)-pad); limits(2) = max(limits(2), att(1)+pad);
        limits(3) = min(limits(3), att(2)-pad); limits(4) = max(limits(4), att(2)+pad);
    end
    nx = 200; ny = 200;
    [grid_X, grid_Y] = meshgrid(linspace(limits(1),limits(2),nx), linspace(limits(3),limits(4),ny));
    xg = [grid_X(:) grid_Y(:)]';
    xd = ds_fun(xg);
    grid_U = reshape(xd(1,:), ny, nx);
    grid_V = reshape(xd(2,:), ny, nx);
end

% ---------------- Trajectories (same call as visualizeEstimatedDS) -----
opt_sim = [];
opt_sim.dt = 0.01; opt_sim.i_max = 10000; opt_sim.tol = 0.005; opt_sim.plot = 0;
[x_sim, ~] = Simulation(x0_sim, [], ds_fun, opt_sim);
dt = opt_sim.dt; tol = opt_sim.tol; i_max = opt_sim.i_max;

save(out_file, 'ds_gmm', 'A_k', 'b_k', 'att', 'P_opt', 'Data', 'limits', ...
     'grid_X', 'grid_Y', 'grid_U', 'grid_V', 'x0_sim', 'x_sim', 'dt', 'tol', 'i_max', '-v7');
fprintf('Saved LPV-DS (d=%d, K=%d) to:\n   %s\n(exported by %s)\n', d, length(ds_gmm.Priors), ...
        out_file, [mfilename('fullpath') '.m']);
end

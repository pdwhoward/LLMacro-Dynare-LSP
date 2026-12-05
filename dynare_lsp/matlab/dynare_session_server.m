function dynare_session_server(workdir, dynare_root)
%DYNARE_SESSION_SERVER  Persistent Dynare runner for one reused MATLAB session.
%
%   Launched once via ``matlab -batch
%   "dynare_session_server('<workdir>','<dynare_matlab_dir>')"``.  It watches
%   WORKDIR for ``<id>.job`` files (JSON ``{mod, out}``), runs each model in
%   this single session, writes the verdict to ``<out>`` atomically, and loops
%   until a ``STOP`` file appears.  Reusing one session avoids paying MATLAB's
%   ~7s startup on every model run.
%
%   The per-model verdict format is identical to ``run_dynare_model.m`` so the
%   Python side (``matlab_runner._shape_from_record``) is unchanged.  A job may
%   also carry a ``solution`` spec; the verdict then includes the re-solved
%   steady state and decision rules (``dump_dynare_solution.m``).

global M_ oo_ options_ %#ok<GVMIS>

% Keep this directory (dump_dynare_solution.m) on the path: run_one changes
% into each model's folder.
addpath(fileparts(mfilename('fullpath')));

try
    if nargin >= 2 && ~isempty(dynare_root) && exist(dynare_root, 'dir')
        if isempty(which('dynare')); addpath(dynare_root); end
    end
catch
end

% File-based readiness signal (robust to -batch stdout buffering).
try
    fid = fopen(fullfile(workdir, 'READY'), 'w'); if fid ~= -1; fclose(fid); end
catch
end

while true
    if exist(fullfile(workdir, 'STOP'), 'file'); break; end
    jobs = dir(fullfile(workdir, '*.job'));
    if isempty(jobs)
        pause(0.03);
        continue;
    end
    [~, ord] = sort([jobs.datenum]);
    jobname = jobs(ord(1)).name;
    jobpath = fullfile(workdir, jobname);
    % Windows can lock a just-renamed file for a moment; a missed job left the
    % caller waiting for its full timeout (pilot review, 2026-12-04).
    spec = [];
    for attempt = 1:10
        try
            spec = jsondecode(fileread(jobpath));
            break;
        catch
            pause(0.1);
        end
    end
    delete(jobpath);
    if isempty(spec) || ~isfield(spec, 'mod') || ~isfield(spec, 'out')
        [jobdir, jobstem] = fileparts(jobpath);
        try
            fid = fopen(fullfile(jobdir, [jobstem '.out']), 'w');
            if fid ~= -1
                fprintf(fid, '%s', jsonencode(struct('status', 'harness_error', ...
                    'error', 'job file could not be read')));
                fclose(fid);
            end
        catch
        end
        continue;
    end
    run_one(spec.mod, spec.out, dynare_root, spec);
end
quit('force');
end


function run_one(model_path, out_json, dynare_root, spec)
% Run one .mod end-to-end; never throws.  Mirrors run_dynare_model.m but does
% NOT quit (the session is reused) and clears every global and the whole base
% workspace first, so a prior model cannot leak into this one. The driver
% runs in the base workspace and leaves each parameter there as a variable
% (RBC's rhoz, EAES's gamma and eps, ...); left in place, a later file could
% use a name it never defines, or find a MATLAB function shadowed (fix check
% 7, 2026-12-04).
clear global;
global M_ oo_ options_ %#ok<GVMIS>
try
    evalin('base', 'clearvars');
catch
end

r = struct();
r.status = 'unknown'; r.error = ''; r.error_id = '';
r.endo_names = {}; r.endo_nbr = [];
r.steady_state = {}; r.eigval_abs = {}; r.n_explosive = [];
r.nstatic = []; r.npred = []; r.nboth = []; r.nfwrd = [];
r.bk_rank_ok = []; r.has_dr = false; r.info = [];

try
    oracle_dir = fileparts(mfilename('fullpath'));
    if isempty(which('llmacro_finite_cell')) && ~isempty(oracle_dir) && exist(oracle_dir, 'dir')
        addpath(oracle_dir);
    end
    if isempty(which('dynare')) && ~isempty(dynare_root) && exist(dynare_root, 'dir')
        addpath(dynare_root);
    end
    if isempty(which('dynare'))
        r.status = 'no_dynare';
        local_write(r, out_json);
        return;
    end

    [mdir, mname] = fileparts(model_path);
    if isempty(mdir); mdir = pwd; end
    old = cd(mdir);
    restore = onCleanup(@() cd(old)); %#ok<NASGU>

    try
        evalc("dynare('" + string(mname) + "','noclearall','nograph','nointeractive','nostrict')");
        r.status = 'success';
    catch ME
        r.status = 'dynare_error';
        r.error = local_trim(ME.message, 1200);
        r.error_id = ME.identifier;
    end

    try
        if ~isempty(M_) && isstruct(M_)
            if isfield(M_, 'endo_names'); r.endo_names = M_.endo_names; end
            if isfield(M_, 'endo_nbr');   r.endo_nbr   = M_.endo_nbr;   end
            if isfield(M_, 'nstatic');    r.nstatic    = M_.nstatic;    end
            if isfield(M_, 'npred');      r.npred      = M_.npred;      end
            if isfield(M_, 'nboth');      r.nboth      = M_.nboth;      end
            if isfield(M_, 'nfwrd');      r.nfwrd      = M_.nfwrd;      end
        end
    catch
    end

    try
        if ~isempty(oo_) && isstruct(oo_) && isfield(oo_, 'steady_state')
            r.steady_state = llmacro_finite_cell(oo_.steady_state);
        end
    catch
    end

    try
        if ~isempty(oo_) && isstruct(oo_) && isfield(oo_, 'dr') ...
                && isstruct(oo_.dr) && isfield(oo_.dr, 'eigval')
            ev = oo_.dr.eigval;
            absev = abs(ev(:)');
            r.eigval_abs  = llmacro_finite_cell(absev);
            r.n_explosive = sum(absev > 1 + 1e-6);
            r.has_dr = true;
            if ~isempty(r.nfwrd) && ~isempty(r.nboth)
                r.bk_rank_ok = (r.n_explosive == (r.nfwrd + r.nboth));
            end
        end
    catch
    end

    % Dynare's solver code: stoch_simul stores info(1) and, under noprint,
    % returns silently when it is nonzero (no stable solution, NaN
    % parameters, steady-state failure, ...).
    r.info = local_info();

    % info(1) = 7 is Dynare's 0/0-eigenvalue check against qz_zero_threshold
    % (default 1e-6). US_AJ16 trips it at isolated ordinary parameter values,
    % and Dynare's own message advises a lower threshold when the model has a
    % unique solution. Retry once at 1e-10 (fix check 4, 2026-12-04).
    if isequal(r.info, 7)
        [info2, ev2] = local_qz_retry();
        if isequal(info2, 0)
            r.info = 0;
            r.qz_retry = true;
            absev = abs(ev2(:)');
            r.eigval_abs  = llmacro_finite_cell(absev);
            r.n_explosive = sum(absev > 1 + 1e-6);
            r.has_dr = true;
            if ~isempty(r.nfwrd) && ~isempty(r.nboth)
                r.bk_rank_ok = (r.n_explosive == (r.nfwrd + r.nboth));
            end
        end
    end

    % A singular system can still return info 0 (for example RBC with the
    % duplicated TFP equation kept and the Euler equation deleted): it is
    % not solved (fix check 6, 2026-12-04).
    if isequal(r.info, 0)
        r.singular = local_singular();
        if r.singular
            r.info = 7;
        end
    end

    % The re-solve resets the parameters and shocks, so it needs only a
    % model that Dynare set up: the run's own solve may have failed at the
    % file's own parameter values (a 'steady' error or a nonzero info).
    if nargin >= 4 && isstruct(spec) && isfield(spec, 'solution') ...
            && any(strcmp(r.status, {'success', 'dynare_error'})) ...
            && local_model_set_up(M_, options_, oo_)
        try
            r.solution = dump_dynare_solution(M_, options_, oo_, spec.solution);
        catch ME3
            r.solution = struct('error', local_trim(ME3.message, 1200));
        end
        r.solution.solved_values = local_solved_values();
    end
catch ME2
    r.status = 'harness_error';
    r.error  = local_trim(ME2.message, 1200);
end

local_write(r, out_json);
end


function ok = local_model_set_up(M_, options_, oo_)
% True when the driver filled in the model structures that a re-solve
% needs; false when the preprocessor failed or the driver stopped early.
ok = false;
try
    need = {'fname', 'endo_names', 'exo_names', 'param_names', 'params', ...
        'Sigma_e', 'lead_lag_incidence', 'endo_nbr', 'exo_nbr', ...
        'orig_endo_nbr', 'nstatic', 'nspred', 'maximum_endo_lag'};
    ok = isstruct(M_) && all(isfield(M_, need)) ...
        && isstruct(options_) && isfield(options_, 'steadystate') ...
        && isstruct(oo_) && isfield(oo_, 'steady_state') ...
        && numel(M_.params) == numel(M_.param_names) ...
        && ~isempty(M_.lead_lag_incidence);
catch
    ok = false;
end
end


function v = local_solved_values()
% The values the run solved with (llmacro_capture_values.m), or [].
global llmacro_solved_values %#ok<GVMIS>
v = llmacro_solved_values;
end


function [info, ev] = local_qz_retry()
% Re-solve the run's model at qz_zero_threshold = 1e-10; info(1) and the
% eigenvalues, or [] when the retry cannot run. A file that sets a tighter
% threshold itself is left alone. On success the lower threshold stays in
% options_ so the solution comparison re-solves with it too.
global M_ oo_ options_ %#ok<GVMIS>
info = []; ev = [];
try
    if isfield(options_, 'qz_zero_threshold') && options_.qz_zero_threshold <= 1e-10
        return
    end
    exo_det = [];
    if isfield(oo_, 'exo_det_steady_state'); exo_det = oo_.exo_det_steady_state(:); end
    ys = oo_.steady_state;
    if isfield(oo_, 'dr') && isstruct(oo_.dr) && isfield(oo_.dr, 'ys') ...
            && numel(oo_.dr.ys) == M_.endo_nbr && isreal(oo_.dr.ys) && all(isfinite(oo_.dr.ys))
        ys = oo_.dr.ys;
    end
    % A singular system (for example a duplicated equation kept and another
    % deleted) also trips info 7; it must stay unsolved (fix check 5).
    if ~isequal(llmacro_full_rank(M_, options_, ys, [oo_.exo_steady_state(:); exo_det]), true)
        return
    end
    opts = options_;
    opts.qz_zero_threshold = 1e-10;
    if ~isfield(opts, 'qz_criterium') || isempty(opts.qz_criterium)
        opts.qz_criterium = 1 + 1e-6;   % stoch_simul restored options_ on failure
    end
    lastwarn('', '');
    [dr, iv] = resol(0, M_, opts, oo_.dr, ys, oo_.exo_steady_state, exo_det);
    if double(iv(1)) == 0 && llmacro_clean_solve(dr, M_)
        info = 0;
        ev = dr.eigval;
        options_.qz_zero_threshold = 1e-10;
    else
        info = 7;
    end
catch
    info = [];
end
end


function s = local_singular()
% True only when the run's model is known to be rank deficient.
global M_ oo_ options_ %#ok<GVMIS>
s = false;
try
    exo_det = [];
    if isfield(oo_, 'exo_det_steady_state'); exo_det = oo_.exo_det_steady_state(:); end
    ys = oo_.steady_state;
    if isfield(oo_, 'dr') && isstruct(oo_.dr) && isfield(oo_.dr, 'ys') ...
            && numel(oo_.dr.ys) == M_.endo_nbr && isreal(oo_.dr.ys) && all(isfinite(oo_.dr.ys))
        ys = oo_.dr.ys;
    end
    s = isequal(llmacro_full_rank(M_, options_, ys, ...
        [oo_.exo_steady_state(:); exo_det]), false);
catch
    s = false;
end
end


function v = local_info()
% info(1) from the base workspace, or [] when the driver set none.
v = [];
try
    if evalin('base', 'exist(''info'', ''var'') == 1')
        iv = evalin('base', 'info');
        if isnumeric(iv) && ~isempty(iv)
            v = double(iv(1));
        end
    end
catch
end
end


function local_write(r, out_json)
% Write JSON to a temp file then rename, so the caller never reads a partial
% file (the renamed <out> is the completion signal).
try
    txt = jsonencode(r);
    tmp = [out_json '.tmp'];
    fid = fopen(tmp, 'w');
    if fid ~= -1
        fwrite(fid, txt, 'char');
        fclose(fid);
        movefile(tmp, out_json, 'f');
    end
catch
end
end


function s = local_trim(s, n)
if ischar(s) && numel(s) > n; s = s(1:n); end
end

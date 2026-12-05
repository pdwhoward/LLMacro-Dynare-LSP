function s = dump_dynare_solution(M_, options_, oo_, spec)
%DUMP_DYNARE_SOLUTION  Steady state and perturbation decision rules, by name.
%
%   S = DUMP_DYNARE_SOLUTION(M_, OPTIONS_, OO_, SPEC) re-solves the model that
%   Dynare just ran and returns its steady state and decision rules keyed by
%   variable name, so two runs of different .mod files (a source model and a
%   repaired copy) can be compared entry by entry.
%
%   SPEC fields (all optional except ORDER):
%     order         1 or 2: perturbation order of the re-solve.
%     param_names   cell of parameter names and PARAM_VALUES their values: each
%     param_values  named parameter that the model declares is set to the value
%                   before the re-solve (the source model's numbers).
%     shock_names   cell of shock names and SIGMA_E their covariance matrix:
%     sigma_e       every entry whose two shocks the model declares is set.
%     qz_criterium  the eigenvalue modulus bound of the re-solve; without it,
%                   stoch_simul's default 1+1e-6 (always reset, never kept
%                   from the run's own options_).
%     steady_state_names   cell of endogenous names (as in ENDO_NAMES below)
%     steady_state_values  and the reference steady state: the starting point
%                   of the steady-state search in the re-solve. A variable
%                   the reference lacks (or whose value is NaN) starts from
%                   the original variable's reference value when it is a lag
%                   auxiliary variable, and otherwise from this run's own
%                   oo_.steady_state (STEADY_STATE_START_FALLBACK lists them).
%                   Without these fields every variable starts from
%                   oo_.steady_state.
%
%   The model only needs to be set up (M_, options_, oo_ filled in by the
%   driver); the run's own stoch_simul may have failed at its own parameter
%   values, since the re-solve uses the reset values.
%
%   Lag auxiliary variables (AUX_ENDO_LAG_<symb_id>_<lag>, AUX_EXO_LAG_...)
%   are named here by their original variable and lag, for example
%   AUX_ENDO_LAG[k,-1], because the generated name embeds the symbol id and
%   changes when declarations are reordered. DYNARE_ENDO_NAMES keeps
%   Dynare's own names.
%
%   Matrices are returned flattened in column-major order with their shape.
%   Rows are in declaration order (Dynare's decision-rule order is undone);
%   ghx columns follow STATE_NAMES and ghu columns follow EXO_NAMES. At order
%   2 the second-order terms are returned as their values at three fixed
%   probe points (deterministic functions of the variable names), not as full
%   Kronecker matrices: QXX(:,k) = ghxx*kron(x_k,x_k), and likewise QXU, QUU.

oracle_dir = fileparts(mfilename('fullpath'));
if ~isempty(oracle_dir) && exist(oracle_dir, 'dir') && isempty(which('llmacro_finite_cell'))
    addpath(oracle_dir);
end

s = struct();
s.error = '';
s.info = [];
s.order = [];

exo = local_names(M_.exo_names);
pnames = local_names(M_.param_names);
[endo, lag_orig] = local_canonical_endo(M_, exo);
s.endo_names = endo;
s.dynare_endo_names = local_names(M_.endo_names);
s.orig_endo_nbr = M_.orig_endo_nbr;
s.exo_names = exo;
s.param_names = pnames;

% --- reset parameters and shock covariances to the reference values ---
reset_params = {};
if isfield(spec, 'param_names') && isfield(spec, 'param_values')
    names = local_names(spec.param_names);
    vals = double(spec.param_values(:));
    for k = 1:min(numel(names), numel(vals))
        i = find(strcmp(pnames, names{k}), 1);
        if ~isempty(i)
            M_.params(i) = vals(k);
            reset_params{end + 1} = names{k}; %#ok<AGROW>
        end
    end
end
s.params_reset = reset_params;

if isfield(spec, 'shock_names') && isfield(spec, 'sigma_e')
    sn = local_names(spec.shock_names);
    ns = numel(sn);
    S = double(spec.sigma_e);
    if numel(S) == ns * ns
        S = reshape(S, ns, ns);
        idx = zeros(1, ns);
        for a = 1:ns
            hit = find(strcmp(exo, sn{a}), 1);
            if ~isempty(hit); idx(a) = hit; end
        end
        for a = 1:ns
            for b = 1:ns
                if idx(a) > 0 && idx(b) > 0
                    M_.Sigma_e(idx(a), idx(b)) = S(a, b);
                end
            end
        end
    end
end

% --- starting point of the steady-state search ---
ys0 = nan(M_.endo_nbr, 1);
if isfield(oo_, 'steady_state') && numel(oo_.steady_state) == M_.endo_nbr
    ys0 = double(oo_.steady_state(:));
end
fallback = {};
if isfield(spec, 'steady_state_names') && isfield(spec, 'steady_state_values')
    rn = local_names(spec.steady_state_names);
    rv = double(spec.steady_state_values(:));
    rn = rn(1:min(numel(rn), numel(rv)));
    ref = containers.Map('KeyType', 'char', 'ValueType', 'double');
    for k = 1:numel(rn)
        if isfinite(rv(k)); ref(rn{k}) = rv(k); end
    end
    for i = 1:M_.endo_nbr
        if isKey(ref, endo{i})
            ys0(i) = ref(endo{i});
        elseif ~isempty(lag_orig{i}) && isKey(ref, lag_orig{i})
            % A lag of x has x's steady state.
            ys0(i) = ref(lag_orig{i});
        else
            fallback{end + 1} = endo{i}; %#ok<AGROW>
        end
    end
end
s.steady_state_start_fallback = fallback;
ys0(~isfinite(ys0)) = 0;

% --- re-solve at the requested order ---
order = double(spec.order);
options_.order = order;
options_.k_order_solver = false;
options_.pruning = false;
options_.noprint = true;
% Reset unconditionally: a repair may set options_.qz_criterium itself (for
% example to 2, which lets an explosive root count as stable), and the
% re-solve must judge stability the way the reference does.
if isfield(spec, 'qz_criterium') && ~isempty(spec.qz_criterium)
    options_.qz_criterium = double(spec.qz_criterium);
else
    options_.qz_criterium = 1 + 1e-6;   % stoch_simul's default
end
dr0 = struct();
if isfield(oo_, 'dr') && isstruct(oo_.dr)
    dr0 = oo_.dr;
end
dr0 = set_state_space(dr0, M_);   % stoch_simul may not have reached this
exo_ss = zeros(M_.exo_nbr, 1);
if isfield(oo_, 'exo_steady_state') && numel(oo_.exo_steady_state) == M_.exo_nbr
    exo_ss = oo_.exo_steady_state(:);
end
exo_det_ss = [];
if isfield(oo_, 'exo_det_steady_state')
    exo_det_ss = oo_.exo_det_steady_state(:);
end
% A steady-state file may read the globals instead of its arguments (for
% example `global M_` in a *_steadystate.m), so the globals carry the reset
% values during the re-solve; the run's own globals come back afterwards.
params0 = M_.params;
restore_globals = local_push_globals(M_, options_); %#ok<NASGU>
[dr, info, M_.params] = resol(0, M_, options_, dr0, ys0, exo_ss, exo_det_ss);
clear restore_globals
% info(1) = 7: Dynare's 0/0-eigenvalue check at qz_zero_threshold (default
% 1e-6) trips at isolated ordinary parameter values of US_AJ16; retry once at
% 1e-10, as the run itself does (dynare_session_server.m, fix check 4).
% A singular system also trips info 7 and stays unsolved: the retry needs a
% full-rank Jacobian, no singular-matrix warning and finite rules (fix check 5).
if info(1) == 7 && (~isfield(options_, 'qz_zero_threshold') ...
        || options_.qz_zero_threshold > 1e-10)
    ys7 = ys0;
    if isfield(dr, 'ys') && numel(dr.ys) == numel(ys0) && all(isfinite(dr.ys))
        ys7 = dr.ys;
    end
    if isequal(llmacro_full_rank(M_, options_, ys7, [exo_ss; exo_det_ss]), true)
        options_.qz_zero_threshold = 1e-10;
        params7 = M_.params;
        M_.params = params0;
        restore_globals = local_push_globals(M_, options_); %#ok<NASGU>
        lastwarn('', '');
        [dr2, info2, params2] = resol(0, M_, options_, dr0, ys0, exo_ss, exo_det_ss);
        clear restore_globals
        if info2(1) == 0 && llmacro_clean_solve(dr2, M_)
            dr = dr2;
            info = info2;
            M_.params = params2;
            s.qz_retry = true;
        else
            M_.params = params7;
        end
    end
end
s.info = double(info(1));
s.order = order;
s.param_values = llmacro_finite_cell(M_.params);
s.sigma_e = llmacro_finite_cell(M_.Sigma_e(:));
if info(1) ~= 0
    return
end

n = M_.endo_nbr;
ov = dr.order_var(:);
nstatic = M_.nstatic;
nspred = M_.nspred;
states = ov(nstatic + 1:nstatic + nspred);
s.state_names = endo(states);
s.ys = llmacro_finite_cell(dr.ys);

ghx = zeros(n, nspred);
ghx(ov, :) = dr.ghx;
s.ghx = llmacro_finite_cell(ghx(:));
s.ghx_shape = [n, nspred];

nexo = M_.exo_nbr;
ghu = zeros(n, nexo);
ghu(ov, :) = dr.ghu;
s.ghu = llmacro_finite_cell(ghu(:));
s.ghu_shape = [n, nexo];

if order >= 2
    nprobe = 3;
    qxx = zeros(n, nprobe);
    qxu = zeros(n, nprobe);
    quu = zeros(n, nprobe);
    for k = 1:nprobe
        x = local_probe(s.state_names, k);
        u = local_probe(exo, k);
        qxx(ov, k) = dr.ghxx * kron(x, x);
        qxu(ov, k) = dr.ghxu * kron(x, u);
        quu(ov, k) = dr.ghuu * kron(u, u);
    end
    ghs2 = zeros(n, 1);
    ghs2(ov) = dr.ghs2;
    s.qxx = llmacro_finite_cell(qxx(:));
    s.qxu = llmacro_finite_cell(qxu(:));
    s.quu = llmacro_finite_cell(quu(:));
    s.q_shape = [n, nprobe];
    s.ghs2 = llmacro_finite_cell(ghs2);
end
end


function restore = local_push_globals(M, opts)
% Set the globals M_ and options_ to M and OPTS; RESTORE (an onCleanup)
% puts the previous values back when it is cleared or goes out of scope.
global M_ options_
saved_M = M_;
saved_options = options_;
M_ = M;
options_ = opts;
restore = onCleanup(@() local_pop_globals(saved_M, saved_options));
end


function local_pop_globals(M, opts)
global M_ options_
M_ = M;
options_ = opts;
end


function [names, lag_orig] = local_canonical_endo(M_, exo)
% Endogenous names with lag auxiliary variables renamed by (variable, lag).
% LAG_ORIG{i} is the original endogenous name for an endogenous lag
% auxiliary variable and '' otherwise.
dyn = local_names(M_.endo_names);
names = dyn;
lag_orig = repmat({''}, 1, numel(dyn));
if ~isfield(M_, 'aux_vars') || isempty(M_.aux_vars) || ~isstruct(M_.aux_vars)
    return
end
av = M_.aux_vars;
for k = 1:numel(av)
    a = av(k);
    if ~isfield(a, 'type') || ~isfield(a, 'endo_index') ...
            || ~isfield(a, 'orig_index') || ~isfield(a, 'orig_lead_lag') ...
            || isempty(a.orig_index) || isempty(a.orig_lead_lag)
        continue
    end
    i = double(a.endo_index);
    if i < 1 || i > numel(dyn)
        continue
    end
    if a.type == 1 && strncmp(dyn{i}, 'AUX_ENDO_LAG_', 13) ...
            && a.orig_index >= 1 && a.orig_index <= M_.orig_endo_nbr
        orig = dyn{a.orig_index};
        names{i} = sprintf('AUX_ENDO_LAG[%s,%d]', orig, round(a.orig_lead_lag));
        lag_orig{i} = orig;
    elseif a.type == 3 && strncmp(dyn{i}, 'AUX_EXO_LAG_', 12) ...
            && a.orig_index >= 1 && a.orig_index <= numel(exo)
        names{i} = sprintf('AUX_EXO_LAG[%s,%d]', exo{a.orig_index}, ...
            round(a.orig_lead_lag));
    end
end
if numel(unique(names)) ~= numel(names)
    % Never merge two variables: keep Dynare's names if renaming collides.
    names = dyn;
    lag_orig = repmat({''}, 1, numel(dyn));
end
end


function c = local_names(v)
% Dynare 7 stores names as a cell column; older code used char matrices.
if ischar(v)
    c = cellstr(v)';
elseif iscell(v)
    c = reshape(v, 1, []);
else
    c = {};
end
end


function v = local_probe(names, k)
% A fixed value in [0.5, 1.5) for each name, the same in every run.
v = zeros(numel(names), 1);
for i = 1:numel(names)
    c = double(names{i});
    h = mod(sum(c .* (1:numel(c))) * 7919 + k * 104729, 1000003);
    v(i) = 0.5 + h / 1000003;
end
end

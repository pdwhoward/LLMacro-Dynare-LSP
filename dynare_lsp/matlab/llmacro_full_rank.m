function ok = llmacro_full_rank(M_, options_, ys, exo_ss)
%LLMACRO_FULL_RANK  True when dynamic Jacobian endogenous columns have full row rank.
%
%   Returns true when full row rank, false when rank-deficient, and [] when it
%   cannot be evaluated (bytecode, non-finite values, or evaluation error). A
%   singular system has rank <= endo_nbr - 1 (singular values near 1e-16,
%   against 1e-3 or more for non-singular models).
ok = [];
try
    if isfield(options_, 'bytecode') && options_.bytecode
        return
    end
    ys = ys(:);
    g1 = feval([M_.fname '.dynamic_g1'], repmat(ys, 3, 1), exo_ss(:), M_.params, ys, ...
        M_.dynamic_g1_sparse_rowval, M_.dynamic_g1_sparse_colval, ...
        M_.dynamic_g1_sparse_colptr);
    ge = full(g1(:, 1:3*M_.endo_nbr));
    if ~all(isreal(ge(:))) || ~all(isfinite(ge(:)))
        return
    end
    rn = sqrt(sum(ge.^2, 2));
    if ~all(rn > 0)
        ok = false;
        return
    end
    ok = rank(ge ./ rn) == M_.endo_nbr;
catch
    ok = [];
end
end

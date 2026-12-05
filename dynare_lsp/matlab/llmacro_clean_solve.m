function ok = llmacro_clean_solve(dr, M_)
%LLMACRO_CLEAN_SOLVE  True when resol raised no singular warning and rules are real and finite.
[~, wid] = lastwarn();
ok = ~any(strcmp(wid, {'MATLAB:singularMatrix', 'MATLAB:nearlySingularMatrix'})) ...
    && isfield(dr, 'ghx') && isreal(dr.ghx) && all(isfinite(dr.ghx(:))) ...
    && (M_.exo_nbr == 0 || (isfield(dr, 'ghu') && isreal(dr.ghu) && all(isfinite(dr.ghu(:)))));
end

function c = llmacro_finite_cell(v)
%LLMACRO_FINITE_CELL  Numeric array -> cell row; non-real or non-finite -> [] (JSON empty array).
v = double(v(:).');
c = num2cell(v);
for i = 1:numel(c)
    if ~isreal(c{i}) || ~isfinite(c{i})
        c{i} = [];
    end
end
end

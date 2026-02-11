function X_mat=ten2mat(X,mode)
%TEN2MAT Matrix unfolding of a 3-dimensional tensor X along a given mode
%   INPUTS:  - X : 3-dimensional tensor
%            - mode = 1 or 2 or 3
%   OUTPUTS: X_mat is the matrix unfolding representation of X
[I,J,K]=size(X);
switch mode
    case 1
        X_mat=reshape(permute(X,[2 3 1]),J*K,I);
    case 2
        X_mat=reshape(permute(X,[1 3 2]),I*K,J);
    case 3
        X_mat=reshape(X,I*J,K);
end
end


function eval = bttc_eval(model_true, model_est)
%BTTC_EVAL evaluates block-term tensor completion.
%   INPUTS:  - model_true : ground truth X, S, C, R, L
%            - model_est  : estimated X, S, C, R, L
%   OUTPUTS: RMSE_X, RMSE_S, RMSE_C, REST, LEST

%% Set dimensions
[I,J,K] = size(model_true.X);

%% Extract from model_true
X_true = model_true.X;
S_true = model_true.S;
C_true = model_true.C;
R_true = model_true.R;

% compute Xr_true
XrCell_true = cell(1,R_true);
for r = 1:R_true
    XrCell_true{r} = reshape(S_true(:,r)*C_true(:,r)',[I,J,K]);
end

%% Extract from model_est
X_est = model_est.X;
S_est = model_est.S;
C_est = model_est.C;
R_est = model_est.R;
L_est = model_est.L;

% add columns if R_est < R_true
if R_est < R_true
    S_est = [S_est,zeros(I*J,R_true-R_est)];
    C_est = [C_est,zeros(K,R_true-R_est)];
    L_est = [L_est,zeros(1,R_true-R_est)];
    R_est = R_true;
end

% compute Xr_est
XrCell_est = cell(1,R_est);
for r = 1:R_est
    XrCell_est{r} = reshape(S_est(:,r)*C_est(:,r)',[I,J,K]);
end

% reset R_est
R_est = model_est.R;

%% RMSE
RMSE_X = norm(X_true(:)-X_est(:),'fro')/norm(X_true(:),'fro');

%% Remove permutation ambiguity
perm_list = perms(1:max(R_true,R_est));
perm_list = perm_list(:,1:R_true);
perm_list = unique(perm_list,'rows');

RMSE_Xr_list = zeros(size(perm_list,1),1);
for p = 1:size(perm_list,1)
    RMSE_Xr_list(p) = sum(cellfun(@(x,y) norm(x(:)-y(:),'fro'),...
        XrCell_true,XrCell_est(perm_list(p,:))));
end
[~,perm_opt] = min(RMSE_Xr_list);
perm_opt     = perm_list(perm_opt,:);

%% LEST
L_est = L_est(perm_opt);

%% Output
eval.RMSE_X = RMSE_X;
eval.REST   = R_est;
eval.LEST   = L_est;

end


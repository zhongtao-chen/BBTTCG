%% Demo
close all; clear; clc; addpath(genpath(pwd)); rng('default');

%% Settings
% dimensions
I = 40; J = 40; K = 40;
% ranks
R = 5;
L = [7,6,5,4,3];
% signal-to-noise ratio
SNR = 10;
% observation ratio
obsRatio = 0.15;
% number of trials
nTrials = 10;
% covariance matrix
theta = sqrt(5);
[x,y] = meshgrid(1:I,1:I);
KA    = exp(-((x-y).^2)/theta^2);
[x,y] = meshgrid(1:J,1:J);
KB    = exp(-((x-y).^2)/theta^2);
[x,y] = meshgrid(1:K,1:K);
KC    = exp(-((x-y).^2)/theta^2);
% Laplacian
epsilon = 1e-6;
theta   = 1;
[x,y]   = meshgrid(1:I,1:I);
LA      = exp(-((x-y).^2)/theta^2);
LA      = diag(sum(LA,2))-LA+epsilon*eye(I);
[x,y]   = meshgrid(1:J,1:J);
LB      = exp(-((x-y).^2)/theta^2);
LB      = diag(sum(LB,2))-LB+epsilon*eye(J);
[x,y]   = meshgrid(1:K,1:K);
LC      = exp(-((x-y).^2)/theta^2);
LC      = diag(sum(LC,2))-LC+epsilon*eye(K);
LCell   = {LA,LB,LC};
% train
R_EST = 10;
L_EST = 10*ones(1,R_EST);
% train
train = @(Y,O) bbttcg_vi(Y,R_EST,L_EST,'obs',O,'LCell',LCell);

%% Generate data
dataCell = cell(nTrials,1);
for trial = 1:nTrials
    % set random seed
    rng(trial);

    % generate ground-truth tensor
    A     = mvnrnd(zeros(I,1),KA,sum(L))';
    A     = (A-mean(A))./std(A);
    B     = mvnrnd(zeros(J,1),KB,sum(L))';
    B     = (B-mean(B))./std(B);
    C     = mvnrnd(zeros(K,1),KC,R)';
    C     = (C-mean(C))./std(C);
    ACell = mat2cell(A,I,L);
    BCell = mat2cell(B,J,L);
    S = zeros(I*J,R);
    for r = 1:R
        S(:,r) = reshape(ACell{r}*BCell{r}',[I*J,1]);
    end
    X = S*C';
    X = reshape(X,[I,J,K]);

    % generate noise
    GN    = randn([I,J,K]);
    sigma = (10^(-SNR/20))*norm(X,'fro')/norm(GN,'fro');

    % generate observation tensor
    Y = X + sigma*GN;

    % save data
    data.X = X;
    data.S = S;
    data.C = C;
    data.R = R;
    data.L = L;
    data.Y = Y;
    dataCell{trial} = data;
end

%% Generate missing pattern
rng(0);
O3D        = zeros(I,J,K);
Omega      = randperm(prod([I,J,K]));
Omega      = Omega(1:round(obsRatio*I*J*K));
O3D(Omega) = 1;

%% Iterate through trials
modelCell   = cell(nTrials,1);
evalCell    = cell(nTrials,1);
timeList    = zeros(nTrials,1);
for trial = 1:nTrials
    fprintf('Running trial %d...\n',trial);
    tic;
    modelCell{trial} = train(dataCell{trial}.Y,O3D);
    timeList(trial)  = toc;
    evalCell{trial}  = bttc_eval(dataCell{trial},modelCell{trial});
end

%% Report results
RMSE_X = mean(cellfun(@(x) x.RMSE_X,evalCell));
REST   = mean(cellfun(@(x) x.REST,evalCell));
LEST   = mean(cell2mat(cellfun(@(x) x.LEST,evalCell,'UniformOutput',false)),1);
rtime  = mean(timeList);

fprintf('\n--------------Bayesian Block-Term Tensor Completion with Graph Information------------------------------------------------\n')
fprintf('Observation ratio = %g, SNR = %g, True Rank = %d, True Block-term Ranks = %s.\n', ...
    obsRatio, SNR, R, mat2str(L));
fprintf('RMSE_X = %g, Estimated Rank = %d, Estimated Block-term Ranks = %s, Runtime = %g.\n', ...
    RMSE_X, REST, mat2str(LEST), rtime);
fprintf('--------------------------------------------------------------------------------------------------------------------------\n')


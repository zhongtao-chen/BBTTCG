function model = bbttcg_vi(Y,R,L,varargin)
%BBTTCG_VI BAYESIAN BLOCK-TERM TENSOR COMPLETION with GRAPH INFORMATION
% via VARIATIONAL INFERENCE
%   INPUTS:  - Y           : observed tensor
%            - R           : initial tensor rank
%            - L           : initial block ranks
%            - 'obs'       : binary (0-1) missing indicator tensor of
%                            the same size as Y (0: missing; 1: observed)
%            - 'init'      : init option ('svd','rand')
%            - 'maxiters'  : maximum number of iterations
%            - 'tol'       : tolerance parameter
%   OUTPUTS: model
%   
%   Author: Zhongtao Chen (ztchen@eee.hku.hk)

%% Set parameters
% set dimensions
[I,J,K] = size(Y);
Lsum    = sum(L);

% set parameters from input or by default
ip = inputParser;
ip.addParameter('obs', ones(size(Y)), @(x) (isnumeric(x) || islogical(x)));
ip.addParameter('LCell', {eye(I),eye(J),eye(K)});
ip.addParameter('maxiters', 200, @isscalar);
ip.addParameter('tol', 1e-5, @isscalar);
ip.parse(varargin{:});

O        = ip.Results.obs;
LCell    = ip.Results.LCell;
maxiters = ip.Results.maxiters;
tol      = ip.Results.tol;

% normalization
Y      = Y.*O;
nObs   = sum(O(:));
dscale = sum((Y(:)-sum(Y(:))/nObs).^2)/nObs;
dscale = sqrt(dscale)/ndims(Y);
Y      = Y./dscale;

% set tensor unfoldings
Y1 = ten2mat(Y,1);
Y2 = ten2mat(Y,2);
Y3 = ten2mat(Y,3);
O1 = ten2mat(O,1);
O2 = ten2mat(O,2);
O3 = ten2mat(O,3);

% set graph regularization
LA = LCell{1};
LB = LCell{2};
LC = LCell{3};

% set non-informative prior hyperparameter
epsilon = 1e-6;

%% Initialization
% A, B, C init
% fill unobserved entries using nearest neighbor        
[x,y,z] = meshgrid(1:I,1:J,1:K);
xo      = x(O(:)==1);
yo      = y(O(:)==1);
zo      = z(O(:)==1);
vo      = Y(:);
vo      = vo(O(:)==1);
v       = griddata(xo,yo,zo,vo,x,y,z,'nearest');
Y       = reshape(v,[I,J,K]);

% svd init
[u,s,v] = svd(ten2mat(Y,3),'econ');
S       = u(:,1:R)*sqrt(s(1:R,1:R));
C       = v(:,1:R)*sqrt(s(1:R,1:R));
ACell   = cell(1,R);
BCell   = cell(1,R);
for r = 1:R
    Sr       = reshape(S(:,r),[I,J]);
    [u,s,v]  = svd(Sr,'econ');
    ACell{r} = u(:,1:L(r))*sqrt(s(1:L(r),1:L(r)));
    BCell{r} = v(:,1:L(r))*sqrt(s(1:L(r),1:L(r)));
end
A = cell2mat(ACell);
B = cell2mat(BCell);

% clear unobserved entries
Y = Y.*O;

CSigma  = repmat(eye(K),[1,1,R]);
CSigmaR = arrayfun(@(k) diag(squeeze(CSigma(k,k,:))),1:K,'UniformOutput',false);
CSigmaR = cat(3,CSigmaR{:});
ECKC    = (khatrirao_fast(C',C')+reshape(CSigmaR,[R*R,K]))';
Cb      = repelem(C,1,L);
CbSigma = repelem(CSigmaR,L,L,1);
ECbKCb  = (khatrirao_fast(Cb',Cb')+reshape(CbSigma,[Lsum*Lsum,K]))';

ASigma  = repmat(eye(I),[1,1,Lsum]);
ASigmaR = arrayfun(@(i) diag(squeeze(ASigma(i,i,:))),1:I,'UniformOutput',false);
ASigmaR = cat(3,ASigmaR{:});
EAKA    = (khatrirao_fast(A',A')+reshape(ASigmaR,[Lsum*Lsum,I]))';

BSigma  = repmat(eye(J),[1,1,Lsum]);
BSigmaR = arrayfun(@(j) diag(squeeze(BSigma(j,j,:))),1:J,'UniformOutput',false);
BSigmaR = cat(3,BSigmaR{:});
EBKB    = (khatrirao_fast(B',B')+reshape(BSigmaR,[Lsum*Lsum,J]))';

% T init
T    = ones(1,Lsum);

% Z init
Z    = ones(1,R);
Zb   = repelem(Z,1,L);

% beta init
beta = 1;

%% Model learning
LBList = zeros(1,maxiters);
for it = 1:maxiters
    %% Update A
    P        = khatrirao_fast(Cb,B);
    EPKP     = khatrirao_fast(ECbKCb,EBKB)';
    EPKPCell = mat2cell(EPKP,Lsum*ones(Lsum,1),J*K);
    for l = 1:Lsum
        ASigma(:,:,l) = (beta*diag(O1'*EPKPCell{l}(l,:)')+Zb(l)*T(l)*LA)^(-1);
        TA     = EPKPCell{l}([1:l-1,l+1:Lsum],:)'*A(:,[1:l-1,l+1:Lsum])';
        A(:,l) = beta*ASigma(:,:,l)*((O1'.*Y1')*P(:,l)-diag(O1'*TA));
    end
    ASigmaR = arrayfun(@(i) diag(squeeze(ASigma(i,i,:))),1:I,'UniformOutput',false);
    ASigmaR = cat(3,ASigmaR{:});
    EAKA    = (khatrirao_fast(A',A')+reshape(ASigmaR,[Lsum*Lsum,I]))';
    ACell   = mat2cell(A,I,L);

    %% Update B
    Q        = khatrirao_fast(Cb,A);
    EQKQ     = khatrirao_fast(ECbKCb,EAKA)';
    EQKQCell = mat2cell(EQKQ,Lsum*ones(Lsum,1),I*K);
    for l = 1:Lsum
        BSigma(:,:,l) = (beta*diag(O2'*EQKQCell{l}(l,:)')+Zb(l)*T(l)*LB)^(-1);
        TB     = EQKQCell{l}([1:l-1,l+1:Lsum],:)'*B(:,[1:l-1,l+1:Lsum])';
        B(:,l) = beta*BSigma(:,:,l)*((O2'.*Y2')*Q(:,l)-diag(O2'*TB));
    end
    BSigmaR = arrayfun(@(j) diag(squeeze(BSigma(j,j,:))),1:J,'UniformOutput',false);
    BSigmaR = cat(3,BSigmaR{:});
    EBKB    = (khatrirao_fast(B',B')+reshape(BSigmaR,[Lsum*Lsum,J]))';
    BCell   = mat2cell(B,J,L);

    %% Update C
    EAKACell = mat2cell(reshape(EAKA',[Lsum,Lsum,I]),L,L,ones(1,I));
    EBKBCell = mat2cell(reshape(EBKB',[Lsum,Lsum,J]),L,L,ones(1,J));
    ESKS = zeros(R*R,I*J);
    for p = 1:R
        for q = 1:R
            EAKACellpq = repmat(squeeze(EAKACell(p,q,:)),[J,1]);
            EBKBCellpq = repelem(squeeze(EBKBCell(p,q,:)),I,1);
            ESKS((p-1)*R+q,:) = cellfun(@(x,y) trace(x'*y),EAKACellpq,EBKBCellpq);
        end
    end
    ESKSCell = mat2cell(ESKS,R*ones(R,1),I*J);
    S = zeros(I*J,R);
    for r = 1:R
        S(:,r) = reshape(ACell{r}*BCell{r}',[I*J,1]);
    end
    for r = 1:R
        CSigma(:,:,r) = (beta*diag(O3'*ESKSCell{r}(r,:)')+Z(r)*LC)^(-1);
        TC     = ESKSCell{r}([1:r-1,r+1:R],:)'*C(:,[1:r-1,r+1:R])';
        C(:,r) = beta*CSigma(:,:,r)*((O3'.*Y3')*S(:,r)-diag(O3'*TC));
    end
    CSigmaR = arrayfun(@(k) diag(squeeze(CSigma(k,k,:))),1:K,'UniformOutput',false);
    CSigmaR = cat(3,CSigmaR{:});
    ECKC    = (khatrirao_fast(C',C')+reshape(CSigmaR,[R*R,K]))';
    Cb      = repelem(C,1,L);
    CbSigma = repelem(CSigmaR,L,L,1);
    ECbKCb  = (khatrirao_fast(Cb',Cb')+reshape(CbSigma,[Lsum*Lsum,K]))';

    %% Update T
    aT = (epsilon+0.5*(I+J))*ones(1,Lsum);
    bT = zeros(1,Lsum);
    for l = 1:Lsum
        bT(l) = trace(LA*ASigma(:,:,l))+A(:,l)'*LA*A(:,l)...
            +trace(LB*BSigma(:,:,l))+B(:,l)'*LB*B(:,l);
    end
    bT = epsilon+0.5*Zb.*bT;
    T  = aT./bT;

    %% Update Z
    aZ = zeros(1,R);
    bZ = zeros(1,R);    
    for r = 1:R
        aZ(r) = epsilon+0.5*((I+J)*L(r)+K);
        bZ(r) = epsilon+0.5*(trace(LC*CSigma(:,:,r))+C(:,r)'*LC*C(:,r));
        for lr = 1:L(r)
            l     = sum(L(1:r-1))+lr;
            bZ(r) = bZ(r)+0.5*T(l)...
                *(trace(LA*ASigma(:,:,l))+A(:,l)'*LA*A(:,l)...
                +trace(LB*BSigma(:,:,l))+B(:,l)'*LB*B(:,l));
        end
    end
    Z  = aZ./bZ;
    Zb = repelem(Z,1,L);

    %% Update beta
    ESKSCell = mat2cell(ESKS',I*J,R*ones(R,1));
    ECKCCell = mat2cell(ECKC,K,R*ones(R,1));
    EX2 = 0;
    for r = 1:R
        EX2 = EX2+O3(:)'*khatrirao_fast(ECKCCell{r},ESKSCell{r})*ones(R,1);
    end
    X     = S*C';
    X     = reshape(X,[I,J,K]);
    err   = Y(:)'*Y(:) - 2*Y(:)'*X(:) + EX2;
    abeta = epsilon + 0.5*nObs;
    bbeta = epsilon + 0.5*err;
    beta  = abeta./bbeta;

    %% Evidence lower bound
    logdet = @(X) 2*sum(log(diag(chol(X))));
    LB1 = -0.5*beta*err;
    LB2 = 0;
    for l = 1:Lsum
        LB2 = LB2-0.5*T(l)*Zb(l)...
            *(trace(LA*ASigma(:,:,l))+A(:,l)'*LA*A(:,l)...
            +trace(LB*BSigma(:,:,l))+B(:,l)'*LB*B(:,l));
    end
    LB3 = 0;
    for r = 1:R
        LB3 = LB3-0.5*Z(r)*(trace(LC*CSigma(:,:,r))+C(:,r)'*LC*C(:,r));
    end
    LB4 = 0.5*sum(arrayfun(@(l) logdet(ASigma(:,:,l)),1:Lsum));
    LB5 = 0.5*sum(arrayfun(@(l) logdet(BSigma(:,:,l)),1:Lsum));
    LB6 = 0.5*sum(arrayfun(@(r) logdet(CSigma(:,:,r)),1:R));
    LB7 = sum(log(psi(aT))+aT.*(1-log(bT)-epsilon./bT));
    LB8 = sum(log(psi(aZ))+aZ.*(1-log(bZ)-epsilon./bZ));
    LB9 = log(psi(abeta))+abeta.*(1-log(bbeta)-epsilon./bbeta);
    LBList(it) = LB1+LB2+LB3+LB4+LB5+LB6+LB7+LB8+LB9;
    if it > 5 && (LBList(it)-LBList(it-1))/abs(LBList(2)) < tol
        break;
    end

    %% Automatic relevance determination
    if it >= 2
        % set resetFlag
        resetFlag = 0;

        % Lr determination
        Lsumold       = Lsum;
        Lcumsumold    = [0,cumsum(L)];
        LrIndicesCell = cell(1,R);
        for r = 1:R
            comPower         = diag(ACell{r}'*ACell{r}+BCell{r}'*BCell{r});
            comTol           = max(comPower)/1e2;
            LrIndicesCell{r} = Lcumsumold(r) + find(comPower > comTol)';
            rankest          = numel(LrIndicesCell{r});
            if rankest < L(r)
                L(r)      = rankest;
                resetFlag = 1;
            end
        end

        % R determination
        comPower = diag(C'*C);
        comTol   = max(comPower)/1e2;
        RIndices = find(comPower > comTol)';
        rankest  = numel(RIndices);
        if rankest < R
            R             = rankest;
            L             = L(RIndices);
            LrIndicesCell = LrIndicesCell(RIndices);
            resetFlag     = 1;
        end

        if resetFlag
            if R == 0
                break;
            end
            
            Lsum        = sum(L);
            LrIndices   = cell2mat(LrIndicesCell);
            LrEKIndices = ones(Lsumold,Lsumold);
            LrEKIndices(LrIndices,LrIndices) = 0;
            LrEKIndices = LrEKIndices(:);

            A       = A(:,LrIndices);
            ASigma  = ASigma(:,:,LrIndices);
            EAKA    = EAKA(:,LrEKIndices==0);

            B       = B(:,LrIndices);
            BSigma  = BSigma(:,:,LrIndices);
            EBKB    = EBKB(:,LrEKIndices==0);

            C      = C(:,RIndices);
            CSigma = CSigma(:,:,RIndices);
            Cb     = repelem(C,1,L);
            ECbKCb = ECbKCb(:,LrEKIndices==0);

            T      = T(LrIndices);

            Z      = Z(RIndices);
            Zb     = repelem(Z,1,L);
        end
    end
end

%% Outputs
model.X      = X*dscale;
model.dscale = dscale;

model.R      = R;
model.L      = L;

model.A      = A;
model.ASigma = ASigma;
model.B      = B;
model.BSigma = BSigma;
model.C      = C;
model.CSigma = CSigma;
model.S      = S;

end


% MAAST 0.4 baseline MHSS reference cases.
addpath(getenv('MAAST_DIR')); addpath(fileparts(mfilename('fullpath')));
assert(strcmpi(getenv('FLEXIBLAS'), 'netlib'));
assert(exist('determine_subsets_v4','file')==2, 'MAAST ARAIM 0.4 is required');
source = fullfile(getenv('MAAST_DIR'),'..','..','maast_araimpb0.4.zip');
fid = fopen(source,'rb'); assert(fid >= 0);
source_sha256 = hash('sha256',char(fread(fid,Inf,'uint8=>uint8')'));
fclose(fid);
assert(strcmp(source_sha256,'1405138c560ffe22805c914054c2a83562a3f90fd2cae2fcabcabac4c93a8c47'));
global PHMI_VERT PHMI_HOR P_THRES PFA_VERT PFA_HOR P_EMT PL_TOL FC_THRES;
global SIG_ACC_MAX_VERT SIG_ACC_MAX_HOR1 SIG_ACC_MAX_HOR2;
PFA_VERT=3.9e-6; PFA_HOR=9e-8; P_EMT=1e-5; PL_TOL=5e-2; FC_THRES=1e-2;
SIG_ACC_MAX_VERT=1.87; SIG_ACC_MAX_HOR1=1e6; SIG_ACC_MAX_HOR2=1e6;
% Cases named in order_caps enumerate at most that many simultaneous fault
% events: maast-order-cap shadows determine_k_subsets and returns no subsets
% above the cap, so determine_subsets_v4 stops after that order.
global MAAST_ORDER_CAP MAAST_DETERMINE_K_SUBSETS;
MAAST_DETERMINE_K_SUBSETS = @determine_k_subsets;
order_cap_dir = fullfile(fileparts(mfilename('fullpath')), 'maast-order-cap');
order_caps = struct('n12_c3_nmax2', 2);
specs = {
 'n06_c1_nominal',6,1,1e-5,0,0.75,0.50,0.75,8e-8;
 'n12_c2_consolidation',12,2,5e-8,1e-4,0.75,0.50,0.75,1e-12;
 'n10_c1_zero_probability',10,1,0,0,0.60,0.40,0.20,8e-8;
 'n12_c2_low_prior',12,2,5e-6,1e-5,1.00,0.60,0.30,8e-8;
 'n18_c3_milestone3',18,3,1e-5,1e-4,0.75,0.50,0.75,8e-8;
 'n24_c2_varied',24,2,2e-5,5e-5,1.20,0.70,0.40,8e-8;
 'n30_c3_low_prior',30,3,1e-6,1e-5,0.90,0.55,0.60,8e-8;
 'n12_c3_nmax3',12,3,5e-4,1e-3,0.75,0.50,0.75,8e-8;
 'n12_c3_nmax2',12,3,5e-4,1e-3,0.75,0.50,0.75,8e-8;
 'n08_c1_pass2_removal',8,1,5e-5,0,0.75,0.50,0.75,1e-10;
 'n05_c1_rounded_no_fault',5,1,2^-55,0,2,1,0.25,0;
 'appendix_d_v3_0',10,2,1e-5,1e-4,0.75,0.50,0.50,8e-8};
app_d_enu = [
  0.0225,  0.9951, -0.0966;
  0.6750, -0.6900, -0.2612;
  0.0723, -0.6601, -0.7477;
 -0.9398,  0.2553, -0.2269;
 -0.5907, -0.7539, -0.2877;
 -0.3236, -0.0354, -0.9455;
 -0.6748,  0.4356, -0.5957;
  0.0938, -0.7004, -0.7075;
  0.5571,  0.3088, -0.7709;
  0.6622,  0.6958, -0.2780];
app_d_cint = [3.8865; 1.4377; 0.8604; 1.6383; 1.3229; 0.8434; 0.8963; 0.8669; 0.8573; 1.3616];
app_d_cacc = [3.5740; 1.1252; 0.5479; 1.3258; 1.0104; 0.5309; 0.5838; 0.5544; 0.5448; 1.0491];
cases=cell(rows(specs),1);
for ci=1:rows(specs)
 name=specs{ci,1}; n=specs{ci,2}; nc=specs{ci,3}; ps=specs{ci,4};
 pc=specs{ci,5}; ura=specs{ci,6}; ure=specs{ci,7}; b=specs{ci,8};
 P_THRES=specs{ci,9};
 PHMI_VERT=9.8e-8; PHMI_HOR=2e-9;
 if strcmp(name, 'n05_c1_rounded_no_fault')
  PHMI_VERT=5*2^-56; PHMI_HOR=PHMI_VERT;
 end
 if strcmp(name, 'appendix_d_v3_0')
  G=[app_d_enu, [ones(5,1); zeros(5,1)], [zeros(5,1); ones(5,1)]];
  elevations=asin(-app_d_enu(:,3));
  sig_int=sqrt(app_d_cint); sig_acc_range=sqrt(app_d_cacc);
  cint=sig_int.^2; cacc=sig_acc_range.^2;
 else
  G=zeros(n,3+nc); elevations=zeros(n,1);
  for ii=0:n-1
   az=mod(137.50776*ii,360)*pi/180; el=(15+60*mod(0.61803*ii,1))*pi/180;
   G(ii+1,1:3)=[-cos(el)*sin(az),-cos(el)*cos(az),-sin(el)];
   G(ii+1,4+mod(ii,nc))=1; elevations(ii+1)=el;
  end
  local=0.25+2*exp(-(elevations*180/pi)/15);
  % The effective range sigmas define the input covariance diagonals.
  sig_int=sqrt(ura^2+local); sig_acc_range=sqrt(ure^2+local);
  cint=sig_int.^2; cacc=sig_acc_range.^2;
 end
 MAAST_ORDER_CAP=Inf;
 if isfield(order_caps, name)
  MAAST_ORDER_CAP=order_caps.(name); addpath(order_cap_dir);
  assert(strcmp(which('determine_k_subsets'), fullfile(order_cap_dir, 'determine_k_subsets.m')));
 end
 [subsets0,pap0,pnm0]=determine_subsets_v4(G,ps,pc,P_THRES,FC_THRES);
 [sigma,sigma_ss,bias,bias_ss,s1,s2,s3,x,chi2]=compute_subset_solutions(G,cint,cacc,b*ones(n,1),zeros(n,1),subsets0,zeros(n,1));
 [sigma,sigma_ss,bias,bias_ss,s1,s2,s3,subsets,pap,pnm]=filter_out_subsets(sigma,sigma_ss,bias,bias_ss,s1,s2,s3,subsets0,pap0,pnm0,x,chi2);
 unmonitorable_count=rows(subsets0)-rows(subsets);
 [t1,t2,t3]=compute_test_thresholds(sigma_ss,bias_ss,PFA_VERT,PFA_HOR);
 probabilities=pap; probabilities(1)=2;
 phmi_v=PHMI_VERT-PHMI_VERT/(PHMI_VERT+PHMI_HOR)*pnm;
 phmi_h=PHMI_HOR/2-0.5*PHMI_HOR/(PHMI_VERT+PHMI_HOR)*pnm;
 [~,a3]=compute_protection_level_v4(sigma(:,3),bias(:,3)+t3,probabilities,phmi_v,PL_TOL);
 [~,a1]=compute_protection_level_v4(sigma(:,1),bias(:,1)+t1,probabilities,phmi_h,PL_TOL);
 [~,a2]=compute_protection_level_v4(sigma(:,2),bias(:,2)+t2,probabilities,phmi_h,PL_TOL);
 removed=find(a3+a2+a1>=1);
 if ~isempty(removed)
  pnm=pnm+sum(probabilities(removed));
  kept=setdiff(1:length(pap),removed);
  subsets=subsets(kept,:); pap=pap(kept); sigma=sigma(kept,:); bias=bias(kept,:);
  [t1,t2,t3]=compute_test_thresholds(sigma_ss(kept,:),bias_ss(kept,:),PFA_VERT,PFA_HOR);
 end
 [vpl,hpl,sig_acc,emt,~,pap_final,pnm_final]=mhss_raim_baseline_v4(G,cint,cacc,b*ones(n,1),zeros(n,1),ps,pc,0,1);
 assert(isequal(num2hex(pap),num2hex(pap_final)));
 assert(strcmp(num2hex(pnm),num2hex(pnm_final)));
 if isfinite(MAAST_ORDER_CAP)
  rmpath(order_cap_dir);
 end
 item.name=name; item.n_sat=n; item.n_const=nc;
 [item.max_fault_order,~]=determine_nmax([ps*ones(n,1);pc*ones(nc,1)],P_THRES);
 item.max_fault_order=min(item.max_fault_order,MAAST_ORDER_CAP);
 item.enumerated_mode_count=rows(subsets0);
 item.unmonitorable_mode_count=unmonitorable_count;
 item.removed_mode_count=numel(removed);
 item.available=isfinite(vpl)&&isfinite(hpl);
 values=struct('p_sat',ps,'p_const',pc,'p_threshold_unmonitored',P_THRES, ...
  'phmi_vert',PHMI_VERT,'phmi_hor',PHMI_HOR, ...
  'bias_m',b,'elevation_rad',elevations','cint_m2',cint','cacc_m2',cacc', ...
  'sigma_int_m',sig_int','sigma_acc_m',sig_acc_range','design_matrix',G, ...
  'excluded',1-subsets,'mode_probability',pap','sigma_int_enu_m',sigma, ...
  'bias_enu_m',bias,'threshold_enu_m',[t1,t2,t3],'p_unmonitored',pnm_final, ...
  'vpl_m',vpl,'hpl_m',hpl,'emt_m',emt,'sigma_acc_v_m',sig_acc);
 for field=fieldnames(values)'
  key=field{1}; entries=values.(key);
  encoded=cell(rows(entries),1);
  for ri=1:rows(entries)
   encoded{ri}=cellstr(num2hex(entries(ri,:)'));
  end
  item.binary64.(key)=encoded;
 end
 cases{ci}=item; clear item;
end
% Four GPS satellites seen from latitude and longitude zero, as the
% four_satellite_geometry inputs of araim_oracles.rs: lines of sight [1 0 0],
% [0.6 0.8 0], [0.6 -0.8 0] and [0.6 0 0.8] in ECEF become these ENU rows,
% with zero fault priors and equal integrity and accuracy sigmas.
G4=[0,0,-1,1; -0.8,0,-0.6,1; 0.8,0,-0.6,1; 0,-0.8,-0.6,1];
extreme_specs = {
 'four_sat_sigma_1e200',1e200,9.8e-8,2e-9,3.9e-6,9e-8,8e-8;
 'four_sat_phmi_1e-320',1,1e-320,0,0,0,0};
extremes=cell(rows(extreme_specs),1);
for ei=1:rows(extreme_specs)
 name=extreme_specs{ei,1}; sig=extreme_specs{ei,2};
 PHMI_VERT=extreme_specs{ei,3}; PHMI_HOR=extreme_specs{ei,4};
 PFA_VERT=extreme_specs{ei,5}; PFA_HOR=extreme_specs{ei,6}; P_THRES=extreme_specs{ei,7};
 cint=sig.^2*ones(4,1); cacc=cint;
 item.name=name;
 values=struct('sigma_m',sig,'cint_m2',cint','cacc_m2',cacc', ...
  'phmi_vert',PHMI_VERT,'phmi_hor',PHMI_HOR,'pfa_vert',PFA_VERT,'pfa_hor',PFA_HOR, ...
  'p_threshold_unmonitored',P_THRES,'design_matrix',G4);
 try
  [vpl,hpl,sig_acc,emt]=mhss_raim_baseline_v4(G4,cint,cacc,zeros(4,1),zeros(4,1),0,0,0,1);
  values.vpl_m=vpl; values.hpl_m=hpl; values.emt_m=emt; values.sigma_acc_v_m=sig_acc;
 catch failure
  item.error=failure.message;
 end
 for field=fieldnames(values)'
  key=field{1}; entries=values.(key);
  encoded=cell(rows(entries),1);
  for ri=1:rows(entries)
   encoded{ri}=cellstr(num2hex(entries(ri,:)'));
  end
  item.binary64.(key)=encoded;
 end
 extremes{ei}=item; clear item;
end
root.provenance.reference_implementation='MAAST ARAIM 0.4';
root.provenance.octave=version();
root.provenance.architecture=computer();
root.provenance.blas_lapack_backend='FlexiBLAS NETLIB';
[status,flexiblas_version]=system('flexiblas --version');
assert(status==0); root.provenance.flexiblas=strtrim(flexiblas_version);
lapack_query=['python3 -c ''import ctypes as c; v=[c.c_int() for _ in range(3)]; ' ...
 'c.CDLL("libflexiblas.so.3").ilaver_(*map(c.byref,v)); ' ...
 'print(".".join(str(i.value) for i in v))'''];
[status,lapack_version]=system(lapack_query);
assert(status==0); root.provenance.lapack=strtrim(lapack_version);
[status,libc_version]=system('python3 -c ''import platform; print(" ".join(platform.libc_ver()))''');
assert(status==0); root.provenance.libc=strtrim(libc_version);
shim_path=fullfile(fileparts(mfilename('fullpath')),'portable-math','math.rs');
root.provenance.portable_math_shim.crate='geometry-oracle-math';
root.provenance.portable_math_shim.libm_version='0.2.16';
root.provenance.portable_math_shim.source_sha256=hash('sha256',fileread(shim_path));
root.provenance.source_url='https://web.stanford.edu/group/scpnt/gpslab/website_files/maast/maast_araimpb0.4.zip';
root.provenance.source_sha256=source_sha256;
root.provenance.generator_sha256=hash('sha256',fileread([mfilename('fullpath'),'.m']));
root.provenance.order_cap_sha256=hash('sha256',fileread(fullfile(order_cap_dir,'determine_k_subsets.m')));
quantile_inputs=[1.5e-10,1.6071428571428572e-9,3.75e-9, ...
 1.2999999999999999e-8,1.392857142857143e-7,3.25e-7, ...
 0.02425,0.05,0.25,0.5,0.75,0.95,0.97575,0.99999, ...
 0.626091539859771729,0.0439338982105255127,0.969937741756439209];
quantile_check=cell(numel(quantile_inputs),1);
for qi=1:numel(quantile_inputs)
 probability=quantile_inputs(qi);
 quantile_check{qi}=struct('probability_bits',num2hex(probability), ...
  'quantile_bits',num2hex(-norminv(probability)));
end
root.provenance.octave_erfcinv.version=version();
root.provenance.octave_erfcinv.architecture=computer();
root.provenance.octave_erfcinv.norminv_sha256=hash('sha256',fileread(which('norminv')));
root.provenance.octave_erfcinv.quantiles=quantile_check;
root.provenance.float_format='binary64 hexadecimal';
root.cases=cases;
root.extremes=extremes;
fid=fopen(getenv('OUT_FILE'),'w'); fprintf(fid,'%s\n',jsonencode(root)); fclose(fid);

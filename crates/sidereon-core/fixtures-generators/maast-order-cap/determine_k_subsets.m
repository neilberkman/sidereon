function subsets_k = determine_k_subsets(n, k)
% MAAST 0.4 determine_k_subsets with no subsets above MAAST_ORDER_CAP events.
% MAAST_DETERMINE_K_SUBSETS is a handle to the MAAST function, taken before
% this directory is added to the path.
global MAAST_ORDER_CAP MAAST_DETERMINE_K_SUBSETS
if k > MAAST_ORDER_CAP
 subsets_k = zeros(0, n);
else
 subsets_k = MAAST_DETERMINE_K_SUBSETS(n, k);
end
end

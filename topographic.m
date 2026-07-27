% Code corresponding to a multimodal and layered topographic paradigm stochastic 
% model with mean flow interaction for studying regime switching, included as an 
% additional repository case study for the paper "Bridging Prediction and 
% Attribution: Identifying Forward and Backward Causal Influence Ranges Using 
% Assimilative Causal Inference".
%
% Authors: Marios Andreou, Nan Chen.
%
% Code Information: Application of conditional Assimilative Causal Inference
% (ACI) and of the associated forward and backward Causal Influence Range (CIR)
% metrics to a stochastic, truncated, layered topographic model for studying
% blocked/unblocked regime switching of a barotropic quasi-geostrophic flow with
% large-scale zonal mean-flow and small-scale potential-vorticity interactions:
%
%     dv_1/dt = -d_1·v_1 - (β-u)·v_2 - ω_1·u + (σ_1/sqrt(2))·dot(W_1),
%     dv_2/dt = -d_1·v_2 + (β-u)·v_1         + (σ_1/sqrt(2))·dot(W_2),
%     dv_3/dt = -d_2·v_3 - (β/2-2u)·v_4 - (ω_2/2)·u + (σ_2/sqrt(2))·dot(W_3),
%     dv_4/dt = -d_2·v_4 + (β/2-2u)·v_3             + (σ_2/sqrt(2))·dot(W_4),
%     dv_5/dt = -d_3·v_5 - (β/3-3u)·v_6 - (ω_3/(3^(p+1)·sqrt(2)))·u + (σ_3/sqrt(2))·dot(W_5),
%     dv_6/dt = -d_3·v_6 + (β/3-3u)·v_5                             + (σ_3/sqrt(2))·dot(W_6),
%     du/dt   = -d_u·u + ω_1·v_1 + 2·ω_2·v_3 + (ω_3/(3^(p-1)·sqrt(2)))·v_5 + σ_u·dot(W_7).
%
% This model is obtained from the barotropic quasi-geostrophic equations for a
% large-scale zonal mean flow over a layered topography on a rotational β-plane,
% defined by a system of PDEs for the large-scale zonal mean flow (positive = 
% eastward) and small-scale zero-mean potential vorticity and streamfunction on 
% a periodic spatial domain, driven by a scalar, constant-in-time, zero-mean 
% topography function: 
%   ➤ https://doi.org/10.1017/CBO9780511616778
%   ➤ https://doi.org/10.1017/S002211208700034X
%   ➤ https://doi.org/10.1007/978-1-4612-4650-3
%   ➤ https://doi.org/10.1007/s003329900065
% This baseline model provides a conceptual closed system describing the 
% anisotropic interactions between large and small scales through the 
% geophysical effects of the zonal mean flow, the β-plane, and the topography, 
% while maintaining the important quadratic invariants of the flow (kinetic 
% energy and large-scale enstrophy) in the absence of damping/dissipation and 
% (stochastic) forcing:
%   ➤ https://doi.org/10.1080/03091928508245436
%   ➤ https://doi.org/10.1073/pnas.1510465112
%   ➤ https://doi.org/10.1175/1520-0469(1996)053%3C0887:SEEATT%3E2.0.CO;2
%   ➤ https://doi.org/10.1175/JAS-D-16-0192.1
% This nonlinear coupling between the small-scale vortical modes and large-scale
% mean flow happens through the topographic stress in the PDEs, which is 
% necessary to enforce conservation of the system’s total (kinetic) energy
% and it is the direct analogue in periodic geometry of the change in time of 
% angular momentum due to mountain torque in spherical geometry.
%
% After assuming a layered topography in a fixed direction on these PDEs, where, 
% without loss of generality under an appropriate scaling/rotation, for this 
% case study we consider one aligned with the y-direction, that is l = (1, 0)ᵀ, 
% which can be thought of as an analogue to a long north-south ridge, then the 
% small-scale nonlinear self-interaction terms vanish identically, while the 
% nonlinear coupling of the small-scale flow with the large-scale zonal mean 
% flow due to topographic stress remains and is responsible for much of the 
% reduced-order model's complex behaviour. With this simplifying assumption, by 
% then adopting a Fourier-mode expansion/ansatz for the small-scale 
% streamfunction and topography, as is usually done in the literature for this 
% model and periodic spatial domain, we can recover the layered topographic ODEs 
% in the Fourier space from the original barotropic quasi-geostrophic PDEs:
%   ➤ https://doi.org/10.1007/s003329900065
%   ➤ https://doi.org/10.1016/j.jcp.2013.10.025
% Due to the real-valued nature of the streamfunction and topography, their
% Fourier coefficients enjoy the conjugate symmetry property (k mode is the
% complex conjugate of the -k mode) due to the reality condition of the Fourier 
% transform.
%
% Following this layered topography assumption and Fourier-basis expansion, by 
% then considering a finite-Fourier truncation of the small-scale streamfunction 
% and topography, while compensating for the information lost in this Galerkin 
% approximation by adding extra dissipation in the form of Ekman damping (to 
% modulate the low-wavenumber modes as is commonly done in geophysical fluid 
% dynamics, see "Rick Salmon. Lectures on Geophysical Fluid Dynamics." and 
% "Andrew Majda and Xiaoming Wang. Nonlinear Dynamics and Statistical Theories 
% for Basic Geophysical Flows.") and additive stochastic noise (to approximate 
% the influence of the truncated high-wavenumber Rossby modes on the retained 
% low-wavenumber modes, while preserving the relevant energy/enstrophy structure 
% of the system), we then arrive at the stochastic, truncated, layered 
% topographic equations.
% 
% To obtain the final form studied in this script, i.e. the seven-dimensional 
% real-valued system outlined above, we follow the same procedure as described 
% in the following papers:
%   ➤ https://doi.org/10.1063/1.5122199 (paper where the exact same truncated, 
%                                        real-valued model is studied 
%                                        extensively and the choice of the model
%                                        parameter values used in this script,
%                                        like the β-plane and choice of 
%                                        topography, is thoroughly justified)
%   ➤ https://doi.org/10.1063/5.0154777
%   ➤ https://doi.org/10.1175/JAS-D-16-0192.1
%   ➤ https://doi.org/10.1016/j.jcp.2013.10.025
% Specifically, after expanding the small-scale streamfunction and topography in 
% Fourier modes and truncate to just the wavenumbers k=±1,±2,±3, and then rotate 
% the real and imaginary streamfunction coefficients by 45 degrees, one finally 
% obtains the seven-dimensional real-valued system from above. Note that the 
% obtained model, before the added dissipation and stochastic forcing, is 
% similar to the Charney and DeVore model for nonlinear atmospheric 
% regime-transition:
%   ➤ https://doi.org/10.1175/1520-0469(1979)036%3C1205:MFEITA%3E2.0.CO;2
%   ➤ https://doi.org/10.1175/1520-0469(2004)061%3C1406:AMFARB%3E2.0.CO;2
%   ➤ https://doi.org/10.1063/1.4984627
% The resulting system is also a conditional Gaussian nonlinear system (CGNS) 
% for the posterior u | (v_1,...,v_6); see Appendix G of the paper. The 
% unobserved scalar variable u is the large-scale zonal mean flow, while the six
% observed variables v_1,...,v_6 encode the real and imaginary parts of the 
% first three retained topographic/Rossby streamfunction modes ψ_1, ψ_2, and 
% ψ_3. The original ψ_k complex modes can be recovered from these by:
%     Re(ψ_k) = (v_{2k}-v_{2k-1})/(2·sqrt(2)),
%     Im(ψ_k) = -(v_{2k}+v_{2k-1})/(2·sqrt(2)),   k=1,2,3,
% due to the 45-degree rotation of the real and imaginary parts of the 
% streamfunction. Under the assumption of zero mean with respect to the spatial 
% average, i.e. we work with anomaly variables spatially, then the zeroth-order 
% Fourier modes of the streamfunction and topography are equal to zero (since 
% these coincide with said spatial average). 
% 
% As noted, Ekman damping and additive stochastic noise approximate the 
% interaction with the truncated high-wavenumber Rossby modes, preserve the 
% relevant energy/enstrophy structure after the Galerkin truncation, and induce 
% statistically representative blocked/unblocked regime switching. In terms of 
% the physical context concerning the seven-dimensional system studied in this 
% script (based on the chosen model parameter values, which are adapted from
% https://doi.org/10.1063/1.5122199, in which proper justifications are also 
% provided):
%   ➤ The ψ_k are only self-coupled through the small-scale mean-flow 
%     interaction by topographic stress.
%   ➤ Regardless of the wavenumber cutoff in the Galerkin truncation, the 
%     truncated energy and enstrophy are still conserved under the system 
%     through Galerkin projection (see "Andrew Majda and Xiaoming Wang. 
%     Nonlinear Dynamics and Statistical Theories for Basic Geophysical Flows.")
%   ➤ The adopted topography in this case study includes small-scale 
%     disturbances (k = ±2, ±3), which based on the layered topographic 
%     functions determine the meridional flows, on top of the large-scale basic 
%     topographic or Rossby mode (k = ±1).
%   ➤ p controls the smoothness of the higher-order modes (in this case just the 
%     third-order one), i.e. the features of the small-scale topography which 
%     alter the streamfunctions. We consider p = 1 in this case study. For p = 2 
%     and uniform topographic strengths/Fourier coefficients, then the 
%     third-order mode of the streamfunction possesses only 10% of the total 
%     energy when compared to the effects of the leading two Fourier modes, 
%     therefore, only weak effects exist in the small-scale topography, while 
%     for p = 0 then all topography modes are nearly equally important 
%     (energy-wise). Also, due to the chosen parameter values in this case 
%     study, the energy in the noise part, σ^2_k/(2·d_k), is roughly 30% as 
%     large as the energy in the deterministic signal, ω^2_k/(2·d_k), as to 
%     compensate for the finite-mode truncation.
%   ➤ The extra stochasticity, while it compensates for the omission of the 
%     truncated small-scale, high-wavenumber modes and allows for a well-posed
%     ACI study, it also improves the system's mixing rate, since the mixing of 
%     the deterministic system is extremely slow and the dynamical behaviour can 
%     strongly depend on the initial value instead of the underlying causal 
%     structure of the system. With the chosen parameter values, the system
%     represents a time scale of relaxation time of roughly 80 time units, which
%     allows for a relatively slow, but not infinitely so, mixing of the system.
%     Furthermore, since we want to take into account both the conservation of 
%     energy and enstrophy into the ACI and CIR study, the Ekman drag damping 
%     and random noise are added to effectively reach the Gaussian invariant 
%     measure, since the resulting system belongs to the physics-constrained 
%     nonlinear model family (due to energy conservation), while also having a 
%     skew-symmetric linear operator:
%       ➤ https://doi.org/10.1175/JAS-D-16-0192.1
%       ➤ https://doi.org/10.1088/0951-7715/26/1/201
%       ➤ https://doi.org/10.1007/978-3-319-32217-9
%
% In this script, ACI and its forward and backward CIR metrics are employed to
% study the following conditional causal relationships:
%     u(t) → ψ_1 | (ψ_2,ψ_3),
%     u(t) → ψ_2 | (ψ_1,ψ_3),
%     u(t) → ψ_3 | (ψ_1,ψ_2),
% over time t∈[0,T], where the target streamfunction mode pair can be chosen
% freely by the user (with the remaining modes being resolved under conditional
% ACI). Therefore, u is treated as the latent candidate cause, the selected ψ_k 
% mode (defined from the real-valued, rotated (v_{2k-1},v_{2k}) pair; see above) 
% is the target observed effect, and the remaining two streamfunction mode pairs 
% (likewise defined by their respective (v_{2k'},v_{2k'-1}) pairs) are assumed 
% to be resolved conditioning variables (and assumed to be observable as well). 
% Operationally, for conditional ACI purposes, the non-target ψ_{k'} modes can 
% be inserted into the model coefficients using their observed/simulated time 
% series, with the Bayesian update for the state estimation of u using only the 
% observations from the selected target observed channel ψ_k mode (i.e. the 
% bivariate pair (v_{2k-1},v_{2k})). This is the explicit model shortcut for 
% conditional ACI: The contribution of the conditioning streamfunction modes is 
% resolved as a prescribed forcing during Bayesian inference, leaving the 
% uncertainty reduction in the state estimation of u(t) attributable to the 
% selected target ψ_k solely. As noted in the original ACI paper,
% https://doi.org/10.1038/s41467-026-68568-0, this is equivalent to "letting the
% marginal uncertainty of the conditioning ψ_{k'} modes in the likelihood to 
% grow to infinity", which is equivalent to setting the elements corresponding 
% to those modes, and specifically their real-valued components 
% (v_{2k'},v_{2k'-1}) since we work with the rotated, real-valued, 
% seven-dimensional representation model from above, in the inverse of the 
% observational noise Grammian matrix to zero during state estimation. This 
% effectively removes the influence of the conditioning modes from the Bayesian 
% update of u(t) while still retaining: (a) Their influence in the dynamics and 
% (b) the observational contributions from the selected target ψ_k mode (i.e. 
% the pair (v_{2k-1},v_{2k})). This latter "masking" procedure is implemented in 
% this script for calculating the conditional ACI and CIR metrics for 
% explicitness.
%
% This additional case study can use the conditional ACI and CIR metrics to 
% assess over time which topographic mode pair most strongly informs the state 
% estimation of the large-scale mean flow u during regime switching (blocked and
% unblocked), if we were to assume full-state observability of the system thus 
% allowing the additional study of the conditional causal relationships 
% ψ_k(t) → u | (ψ_{k'},ψ_{k''}) for k,k',k''∈{1,2,3} and k≠k'≠k''; the 
% large-scale mode ψ_1 can be associated with topographic/Rossby-wave precursors 
% to dynamical bifurcation-like transitions with distinct early warning signals, 
% while the smaller-scale disturbances ψ_2 and ψ_3 can induce less predictable, 
% noise-induced switching behaviour. But, here we instead study the conditional 
% causal relationships u(t) → ψ_k | (ψ_{k'},ψ_{k''}). Nevertheless, the 
% subsequent script can be easily adapted for this former line of investigation 
% with the appropriate modifications since the underlying real-valued seven 
% dimensional system is also a CGNS for the posterior (ψ_1,ψ_2,ψ_3) | u. Forward 
% CIR analysis of the u-causal relationships assesses how long the current 
% mean-flow state u(t) remains predictively informative for the future target 
% streamfunction mode, while backward CIR analysis attributes the current target 
% mode ψ_k(T) to past states of u. This script's analyses are not included in 
% the paper or its appendix, but is included in the repository as an additional 
% case study for the interested reader.
%
% This script also implements the following optional studies and analyses:
%
%     (i)   Optional calculation of the exact objective forward CIR using the 
%           ε-average definition of the subjective forward CIR, together with 
%           an exact-vs-approximate objective forward CIR comparison plot.
%     (ii)  Optional calculation of the exact objective backward CIR using the 
%           ε-average definition of the subjective backward CIR, together with 
%           an exact-vs-approximate objective backward CIR comparison plot.
%     (iii) Optional calculation of the normalised forward CIR metric δ^f(T';t) 
%           and its heatmap over natural time t and lagged observational time 
%           after t, T'-t.
%     (iv)  Optional calculation of the normalised complete backward CIR metric,
%           lim_{T'→T^-} δ^b(t;T'), using the discrete-time adaptive-lag online 
%           smoother approximation from Appendix G of the paper, and its heatmap 
%           over observational time T and backward lag T-t. Here T denotes the 
%           current online-smoother observation time, not the terminal 
%           simulation time.
%
% The exact objective forward and backward CIRs are defined in Eqs. (10) and 
% (18) of the paper, respectively, as ε-average integrals of the corresponding 
% subjective CIRs, while their computationally efficient approximations are
% correspondingly defined in Eqs. (12) and (20), as time integrals of the 
% corresponding CIR relative-entropy-based metrics (specifically, their L1-to-L∞ 
% ratio). These approximations become exact under the monotonicity conditions 
% described in the paper for the respective CIR metrics, which hold to a 
% satisfactory degree for general complex dynamical systems. In general, they 
% act as lower- and upper-bounding approximations to the exact CIRs, 
% respectively.
%
% Written and tested in MATLAB R2024b.
%
% MATLAB Toolbox and M-file Requirements:
%
% Code used to obtain the required m-file scripts and MATLAB toolboxes:
% [fList, pList] = matlab.codetools.requiredFilesAndProducts('topographic.m');
%
% M-file Scripts:
%   ➤ topographic.m
%   ➤ progress_bar.m
%   ➤ simps.m (https://www.mathworks.com/matlabcentral/fileexchange/25754-simpson-s-rule-for-numerical-integration)
%   ➤ shared_helper.m
%
% Data:
%   ➤ N/A - The script utilises synthetic observations simulated by the model
%
% Toolboxes:
%   ➤ Statistics and Machine Learning Toolbox
%   ➤ Econometrics Toolbox
%
% GitHub Repository: https://github.com/marandmath/FBCIR_code
% MIT License Information: https://github.com/marandmath/FBCIR_code/blob/main/LICENSE

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  USER CONTROLS  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Fixing the random seed for reproducibility across each simulation.
rng(60)

% Total number of time steps within the given time interval.
N = 500000;
% Numerical integration time step.
dt = 0.005;
% Total simulation time.
T = N*dt;

% Plotting time window for the initial simulation results figures.
time_start_plot = 0;
time_end_plot = T;

% This threshold is used to treat small relative-entropy-based CIR-metric maxima 
% at each time as non-causal so as to avoid operationally inflated objective 
% forward and backward CIR lengths (both exact and approximate), as well as 
% optional normalised CIR-metric heatmaps, caused by normalising floating-point 
% noise when dividing by the L∞ norm of the respective relative-entropy-based 
% CIR metric.
RE_metric_threshold = 1e-8;

% Optional repository diagnostics; see the script's header for details. Set any
% flag to false to skip only that extra calculation/plot.
calculate_and_plot_exact_objective_forward_CIR = false;
calculate_and_plot_exact_objective_backward_CIR = false;
calculate_and_plot_normalised_forward_CIR_metric = false;
calculate_and_plot_normalised_backward_CIR_metric = false;

% Optional normalised CIR metric (forward and complete backward CIR metrics) 
% heatmap display-lag windows for optimal plotting. Defining them before the CIR 
% metric loops so that we retain only the necessary displayed metric rows for 
% this optionally plotted heatmap instead of a full O(N²) cache, without 
% changing the actual mathematical logic or displayed metric values.
% The smaller current-time-centred lagged observational time window for optimal 
% plotting (avoiding O(N²) memory-heavy plots) of the normalised forward CIR 
% metric heatmap, 
%     δ^f(T';t)/max{δ^f(T';t): T'∈[t,T]},
% over the natural time t in the ACI and CIR analysis window 
% [analysis_time_start,analysis_time_end] and lagged observational time after t, 
% T'-t ∈ [0,lag_obs_time_end_plot], where:
%     lag_obs_time_end_plot = T'-t ∈ [0,analysis_time_end-analysis_time_start].
% Note that, by definition of the forward CIR metric, T'∈[t,T] at each t.
lag_obs_time_end_plot = 5;
% The smaller natural-time-centred, current-observational-time-based backward
% lag window for optimal plotting (avoiding O(N²) memory-heavy plots) of the 
% normalised complete backward CIR metric heatmap, 
%     lim_{T'→T^-} δ^b(t;T')/max_t{lim_{T'→T^-} δ^b(t;T')},
% over the observational time T in the ACI and CIR analysis window 
% [analysis_time_start,analysis_time_end] and backward lag before T, 
% T-t ∈ [0,back_lag_time_end_plot], where:
%     back_lag_time_end_plot = T-t ∈ [0,analysis_time_end-analysis_time_start].
% Note that the t-maximum in the normalised complete backward CIR metric is 
% taken over the retained natural-time window (shortened by lag_bound; see 
% "BACKWARD CIR" section of the script below), while still considering the
% ACI and CIR analysis window of [analysis_time_start,analysis_time_end], i.e.
%     t ∈ [T-lag_bound,T] 
%         = [min{analysis_time_start, analysis_time_end-lag_bound},analysis_time_end]
%         = [{earliest retained t closer to t=0},analysis_time_end] ⊆ [analysis_time_start,analysis_time_end].
% Note that, by definition of the (complete) backward CIR metric through a fixed
% but arbitrary observational time T, T-t is the backward lag before the current 
% observational time T.
back_lag_time_end_plot = 5;
% To understand the "ACI and CIR analysis window/interval" concept from above, 
% see the beginning of the "ACI ANALYSIS" section below for details and context.

% Conditional topographic causal relationship to study. Choose exactly one of
% the three conditional links for each run; the same conditional ACI and CIR
% implementation is used after changing only the target and conditioning
% observed streamfunction-mode pairs during the conditional ACI and CIR 
% analysis. Available options: "u_to_psi_1_given_psi_2_psi_3", 
% "u_to_psi_2_given_psi_1_psi_3", and "u_to_psi_3_given_psi_1_psi_2".
conditional_relationship_to_study = "u_to_psi_1_given_psi_2_psi_3";
% Choosing the target effect observed channel indices (and by extension the
% conditioning/non-target indices as well) used by conditional ACI, as well as
% the associated plotting titles, based on the conditional relationship to be
% studied, with the observed vector ordered as (v_1,v_2,v_3,v_4,v_5,v_6), with
% (v_{2k-1},v_{2k}) corresponding to the real and imaginary parts of the 
% retained topographic streamfunction mode ψ_k, k=1,2,3.
if conditional_relationship_to_study == "u_to_psi_1_given_psi_2_psi_3"
    % Conditional causal relationship u(t) → ψ_1 | (ψ_2,ψ_3).
    selected_target_obs_indices = 1:2;
    selected_forward_relationship_title = 'u(t) \rightarrow ψ_1 | (ψ_2,ψ_3)';
    selected_backward_relationship_title = 'u \rightarrow ψ_1(T) | (ψ_2,ψ_3)';
elseif conditional_relationship_to_study == "u_to_psi_2_given_psi_1_psi_3"
    % Conditional causal relationship u(t) → ψ_2 | (ψ_1,ψ_3).
    selected_target_obs_indices = 3:4;
    selected_forward_relationship_title = 'u(t) \rightarrow ψ_2 | (ψ_1,ψ_3)';
    selected_backward_relationship_title = 'u \rightarrow ψ_2(T) | (ψ_1,ψ_3)';
elseif conditional_relationship_to_study == "u_to_psi_3_given_psi_1_psi_2"
    % Conditional causal relationship u(t) → ψ_3 | (ψ_1,ψ_2).
    selected_target_obs_indices = 5:6;
    selected_forward_relationship_title = 'u(t) \rightarrow ψ_3 | (ψ_1,ψ_2)';
    selected_backward_relationship_title = 'u \rightarrow ψ_3(T) | (ψ_1,ψ_2)';
else
    error('Unknown conditional_relationship_to_study value. Use "u_to_psi_1_given_psi_2_psi_3", "u_to_psi_2_given_psi_1_psi_3", or "u_to_psi_3_given_psi_1_psi_2".')
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  MODEL SETUP  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Dimension of the full observational vector, with the non-target topographic
% streamfunction modes to be resolved under conditional ACI, and the chosen ψ_k
% mode pair being the target effect to be studied. The real-valued 
% observed/resolved vector is ordered as ((v_1,v_2),(v_3,v_4),(v_5,v_6)) in this 
% script, corresponding to the complex-valued streamfunction Fourier modes 
% (ψ_1,ψ_2,ψ_3), respectively. The latent candidate cause u is scalar and is 
% therefore stored using single-index arrays throughout the filtering, 
% smoothing, and conditional ACI and CIR calculations.
modes = 3;
obs_dim = 2*modes;

% Throughout the script, x is used for the observed variables (v_1,...,v_6) and 
% y is used to denote the latent variable u, so as to be consistent with the 
% CGNS notation from Appendix G of the paper. As for conditional ACI, using the 
% notation from Appendix A of the paper, the target effect variable is 
% x_A = ψ_k, while the conditioning non-target variables x_B are the remaining 
% two streamfunction modes, x_B = (ψ_{k'},ψ_{k''}) for k,k',k''∈{1,2,3} and 
% k≠k'≠k'' (all encoded through the real-valued, rotated coordinates 
% (v_1,...,v_6) in this script).

% Physical state variables of the seven-dimensional topographic model. The 
% variable u denotes the unobserved large-scale zonal mean-flow candidate cause, 
% while v denotes the real-valued observed rotated streamfunction coordinates 
% (v_1,...,v_6) encoding ψ_1, ψ_2, and ψ_3.
v = zeros(obs_dim, N+1);
u = zeros(1, N+1);

% β-plane/Coriolis parameter controlling Rossby-wave propagation.
beta = 2;
% Common Ekman damping parameter for u and all retained streamfunction modes, 
% i.e. d_u = d_1 = d_2 = d_3 = d.
d = 1/40;
% Smoothness parameter controlling the strength of the third topographic mode.
p = 1;
% Topographic strength parameter used to define H_k = strength·sqrt(2)/2^k.
topographic_strength = 2;
% Topographic Fourier-mode amplitudes and the corresponding ω_k = H_k/sqrt(2).
H = topographic_strength*sqrt(2)./2.^(1:modes);
omega_k = H/sqrt(2);
% Additive/state-independent noise/diffusion amplitudes in the rotated
% streamfunction coordinates. The matrix S_x below includes the extra 1/sqrt(2)
% factor coming from decomposing the complex streamfunction modes into real and
% imaginary parts.
sigma_v = [
    1/(20*sqrt(2));
    1/(20*sqrt(2));
    1/(20*sqrt(2));
    1/(20*sqrt(2));
    1/(20*3^p*sqrt(2));
    1/(20*3^p*sqrt(2))
];
% Additive/state-independent noise/diffusion amplitude in the large-scale mean
% flow u.
sigma_u = 1/(20*sqrt(2));

% CGNS representation with u latent and v = (v_1,...,v_6) observed; the "^x" and
% "^y" superscripts used in this script denote the observable (i.e. v) and
% unobservable (i.e. u) processes, respectively, and are used solely for
% consistency with the notation in Appendix G of the paper.
%     dv = [L^x(t,v)·u + f^x(t,v)]dt + S^x(t,v)·dW_x,
%     du = [L^y(t,v)·u + f^y(t,v)]dt + S^y(t,v)·dW_y.

% Observable coefficient matrix: Feedback of u in v.
L_x = zeros(obs_dim, N+1);
% Forcing in the observable process.
f_x = zeros(obs_dim, N+1);
% Noise feedback matrix in the observable process.
S_x = diag(sigma_v)/sqrt(2);

% Unobservable coefficient matrix: Feedback of u in u.
L_y = -d;
% Forcing in the unobservable process.
f_y = zeros(1, N+1);
% Noise feedback matrix in the unobservable process.
S_y = sigma_u;

% Set the initial conditions accordingly through u(1) and v(:,1), if necessary. 
% The default initial conditions are set to zero, which is a valid choice for 
% this model.

% Initiating the time-dependent model components.
L_x(:, 1) = [
    v(2, 1) - omega_k(1);
    -v(1, 1);
    2*v(4, 1) - omega_k(2)/2;
    -2*v(3, 1);
    3*v(6, 1) - omega_k(3)/(sqrt(2)*3^(p+1));
    -3*v(5, 1)
];
f_x(:, 1) = [
    -d*v(1, 1) - beta*v(2, 1);
    -d*v(2, 1) + beta*v(1, 1);
    -d*v(3, 1) - beta*v(4, 1)/2;
    -d*v(4, 1) + beta*v(3, 1)/2;
    -d*v(5, 1) - beta*v(6, 1)/3;
    -d*v(6, 1) + beta*v(5, 1)/3
];
f_y(1) = omega_k(1)*v(1, 1) + 2*omega_k(2)*v(3, 1) + omega_k(3)*v(5, 1)/(sqrt(2)*3^(p-1));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%  GENERATING THE TRUE SIGNALS  %%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Used for the text-based progress bar.
start_time = tic;

for j = 2:N+1

    % Text-based progress bar.
    progress_bar('Simulation of the Topographic Model', j-1, N, start_time);

    % Wiener increments.
    dW_v = sqrt(dt)*randn(obs_dim, 1);
    dW_u = sqrt(dt)*randn;

    % Euler-Maruyama update of the state variables based on the dynamical model.
    v(:, j) = v(:, j-1) + (L_x(:, j-1)*u(j-1) + f_x(:, j-1))*dt + S_x*dW_v;
    u(j) = u(j-1) + (L_y*u(j-1) + f_y(j-1))*dt + S_y*dW_u;

    % Updating the time-dependent model components.
    L_x(:, j) = [
        v(2, j) - omega_k(1);
        -v(1, j);
        2*v(4, j) - omega_k(2)/2;
        -2*v(3, j);
        3*v(6, j) - omega_k(3)/(sqrt(2)*3^(p+1));
        -3*v(5, j)
    ];
    f_x(:, j) = [
        -d*v(1, j) - beta*v(2, j);
        -d*v(2, j) + beta*v(1, j);
        -d*v(3, j) - beta*v(4, j)/2;
        -d*v(4, j) + beta*v(3, j)/2;
        -d*v(5, j) - beta*v(6, j)/3;
        -d*v(6, j) + beta*v(5, j)/3
    ];
    f_y(j) = omega_k(1)*v(1, j) + 2*omega_k(2)*v(3, j) + omega_k(3)*v(5, j)/(sqrt(2)*3^(p-1));

end

% Observed physical state vector of the topographic model, ordered as
% (v_1,v_2,v_3,v_4,v_5,v_6), with (v_{2k-1},v_{2k}) corresponding to ψ_k for
% k=1,2,3, for the purposes of plotting, diagnostics, and conditional ACI and 
% CIR analysis for the latent candidate cause u.
observed_state = v;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%  PLOTTING MODEL DIAGNOSTICS  %%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

plot_idx = round(time_start_plot/dt)+1:round(time_end_plot/dt)+1;
plot_time = (plot_idx - 1)*dt;
% Real and imaginary parts of the retained topographic streamfunction modes,
% reconstructed from the real-valued, rotated coordinates v_1,...,v_6.
psi_real = [
    (v(2, :) - v(1, :))/(2*sqrt(2));
    (v(4, :) - v(3, :))/(2*sqrt(2));
    (v(6, :) - v(5, :))/(2*sqrt(2))
];
psi_imag = [
    -(v(2, :) + v(1, :))/(2*sqrt(2));
    -(v(4, :) + v(3, :))/(2*sqrt(2));
    -(v(6, :) + v(5, :))/(2*sqrt(2))
];

% 2D phase-space projection plots illustrating the topographic 
% streamfunction-mode geometry and its interaction with the large-scale zonal 
% mean flow u.
figure('WindowState', 'maximized');

for mode_idx = 1:modes
    subplot(2, 3, mode_idx)
    plot(psi_real(mode_idx, plot_idx), psi_imag(mode_idx, plot_idx), 'k', LineWidth=1)
    xlabel(sprintf('Re(ψ_%d)', mode_idx))
    ylabel(sprintf('Im(ψ_%d)', mode_idx))
    title(sprintf('Phase Plot (Re(ψ_%d),Im(ψ_%d))', mode_idx, mode_idx))
    box on
    grid on
    fontsize(16, 'points')

    subplot(2, 3, mode_idx + modes)
    plot(u(plot_idx), psi_real(mode_idx, plot_idx), 'k', LineWidth=1)
    xlabel('u')
    ylabel(sprintf('Re(ψ_%d)', mode_idx))
    title(sprintf('Phase Plot (u,Re(ψ_%d))', mode_idx))
    box on
    grid on
    fontsize(16, 'points')
end

% Time series, time-averaged marginal PDFs, and ACFs of the latent large-scale 
% zonal mean flow u and the retained topographic streamfunction modes.
figure('WindowState', 'maximized');

diagnostic_series = [u; psi_real(1, :); psi_imag(1, :); psi_real(2, :); psi_imag(2, :); psi_real(3, :); psi_imag(3, :)];
diagnostic_labels = {'u', 'Re(ψ_1)', 'Im(ψ_1)', 'Re(ψ_2)', 'Im(ψ_2)', 'Re(ψ_3)', 'Im(ψ_3)'};
diagnostic_colours = {[0 0.247 0.541], 'k', 'k', [0.850 0.325 0.098], [0.850 0.325 0.098], 'm', 'm'};
acf_lag_count = min(round((time_end_plot - time_start_plot)/(4*dt)), length(plot_idx)-1);
acf_lag_time = (0:acf_lag_count)*dt;
for diag_idx = 1:length(diagnostic_labels)
    subplot(length(diagnostic_labels), 4, 4*(diag_idx-1) + [1, 2])
    plot(plot_time, diagnostic_series(diag_idx, plot_idx), 'Color', diagnostic_colours{diag_idx}, LineWidth=1)
    if diag_idx == length(diagnostic_labels)
        xlabel('t')
    end
    ylabel(diagnostic_labels{diag_idx})
    title(['Time Series of ', diagnostic_labels{diag_idx}], 'Interpreter', 'tex')
    box on
    grid on
    fontsize(16, 'points')

    subplot(length(diagnostic_labels), 4, 4*(diag_idx-1) + 3)
    pdf_grid = linspace(min(diagnostic_series(diag_idx, plot_idx)), max(diagnostic_series(diag_idx, plot_idx)), 250);
    tavg_pdf = ksdensity(diagnostic_series(diag_idx, plot_idx), pdf_grid);
    plot(pdf_grid, tavg_pdf, 'Color', diagnostic_colours{diag_idx}, LineWidth=1)
    hold on
    mean_diagnostic = mean(diagnostic_series(diag_idx, plot_idx));
    std_diagnostic = std(diagnostic_series(diag_idx, plot_idx));
    plot(pdf_grid, normpdf(pdf_grid, mean_diagnostic, std_diagnostic), 'g--', LineWidth=1)
    xlabel(diagnostic_labels{diag_idx})
    ylabel(['p(', diagnostic_labels{diag_idx}, ')'])
    title(['PDF of ', diagnostic_labels{diag_idx}], 'Interpreter', 'tex')
    if diag_idx == 1
        legend('Empirical', 'Gaussian Fit', Location='best')
    end
    box on
    grid on
    fontsize(16, 'points')

    subplot(length(diagnostic_labels), 4, 4*diag_idx)
    acf_values = autocorr(diagnostic_series(diag_idx, plot_idx), NumLags=acf_lag_count);
    plot(acf_lag_time, acf_values, 'Color', diagnostic_colours{diag_idx}, LineWidth=1)
    xlabel('Lag Time')
    ylabel('ACF')
    title(['ACF of ', diagnostic_labels{diag_idx}], 'Interpreter', 'tex')
    box on
    grid on
    fontsize(16, 'points')
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  FILTERING  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Inverse of the observational noise Grammian matrix defining the weight of the
% observational influence on the Bayesian update of the unobserved scalar u(t);
% noisier observations have less impact on the posterior uncertainty reduction
% of u(t). Using this fact, for conditional ACI, this matrix is also the
% precision mask that selects which observable streamfunction mode pair is 
% allowed to reduce the posterior uncertainty of u(t) and therefore be 
% considered the effect in the candidate causal link: Based on the ordering
% (v_1,v_2,v_3,v_4,v_5,v_6), selected_target_obs_indices = 1:2 corresponds to
% target ψ_1, resolved (ψ_2,ψ_3) (u(t) → ψ_1 | (ψ_2,ψ_3)); 
% selected_target_obs_indices = 3:4 corresponds to target ψ_2, resolved 
% (ψ_1,ψ_3) (u(t) → ψ_2 | (ψ_1,ψ_3)); and selected_target_obs_indices = 5:6 
% corresponds to target ψ_3, resolved (ψ_1,ψ_2) (u(t) → ψ_3 | (ψ_1,ψ_2)). 
% Setting the elements corresponding to the resolved conditioning streamfunction 
% modes in this matrix to zero simulates setting the marginal uncertainty of 
% the corresponding real-valued, rotated (v_{2k-1},v_{2k}) variables in the 
% likelihood to infinity (e.g. if selected_target_obs_indices = 1:2, so we 
% resolve (v_3,...,v_6) or (ψ_2,ψ_3), then only S_xoS_x_inv(1,1) and 
% S_xoS_x_inv(2,2) are nonzero, which corresponds to 1/(σ_3/sqrt(2))^2 → 0, ..., 
% 1/(σ_6/sqrt(2))^2 → 0 and similarly for the (v_3,...,v_6) correlations in the
% corresponding off-diagonal elements of S_xoS_x_inv, which are already zero due 
% to the independent additive noise in the dynamics, as in this limiting regime 
% the resolved conditioned (v_3,...,v_6) can be thought of as diffuse or flat
% Bayesian priors). Therefore, we remove the direct observational uncertainty 
% reduction for u(t) from these streamfunction modes while still retaining: 
% (a) That from the target observed streamfunction mode pair and (b) the 
% conditioning streamfunction modes' influence in the dynamics of u(t).
S_xoS_x_inv = zeros(obs_dim, obs_dim);
for target_idx = selected_target_obs_indices
    S_xoS_x_inv(target_idx, target_idx) = 1/S_x(target_idx, target_idx)^2;
end

% Grammian of the unobservable process noise feedback.
S_yoS_y = S_y^2;

% Posterior filter mean of the latent variable u.
filter_mean = zeros(1, N+1);
% Initial value of the posterior filter mean.
filter_mean(1) = u(1); mu0 = filter_mean(1);
% Posterior filter covariance matrix of the latent variable u.
filter_cov = zeros(1, N+1);
% Initial value of the posterior filter covariance. Choosing a positive definite 
% matrix to preserve the positive-definiteness of the posterior covariance 
% matrices over time.
filter_cov(1) = 0.1; R0 = filter_cov(1);

% Used for the text-based progress bar.
start_time = tic;

for j = 2:N+1

    % Text-based progress bar.
    progress_bar('Filter Algorithm', j-1, N, start_time);

    dx_obs = observed_state(:, j) - observed_state(:, j-1);
    filter_gain_aux = R0*L_x(:, j-1)';

    % Update the posterior filter mean and posterior filter covariance using the
    % optimal nonlinear filter state estimation equations for CGNSs; see Theorem 
    % 2.1 in Section 2.1.2 of the Supplementary Information in the original ACI 
    % paper, https://doi.org/10.1038/s41467-026-68568-0.
    mu = mu0 + (L_y*mu0 + f_y(j-1))*dt ...
             + filter_gain_aux*S_xoS_x_inv*(dx_obs - (L_x(:, j-1)*mu0 + f_x(:, j-1))*dt);
    R = R0 + (L_y*R0 + R0*L_y' + S_yoS_y)*dt ...
           - (filter_gain_aux*S_xoS_x_inv*filter_gain_aux')*dt;

    filter_mean(j) = mu; mu0 = filter_mean(j);
    filter_cov(j) = R; R0 = filter_cov(j);

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  SMOOTHING  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Posterior smoother mean of the latent variable u.
smoother_mean = zeros(1, N+1);
% Posterior smoother covariance matrix of the latent variable u.
smoother_cov = zeros(1, N+1);
% Smoother runs backwards: "Initial" values of the smoother statistics (i.e. at
% the last time instant T) are the corresponding posterior filter statistics.
smoother_mean(N+1) = filter_mean(N+1); muT = smoother_mean(N+1);
smoother_cov(N+1) = filter_cov(N+1); RT = smoother_cov(N+1);

% Auxiliary matrices used for the calculation of the online smoother for this
% CGNS. The online smoother is required for the calculation of the subjective
% and objective forward and backward CIR lengths of the selected topographic 
% model conditional causal relationship at each time t∈[0,T]. Notation used is
% consistent with that of the original CGNS online smoother work:
%   ➤ https://doi.org/10.1007/s00332-026-10271-x
% and the accompanying martingale-free introduction to CGNSs paper:
%   ➤ https://doi.org/10.3390/e27010002
E_j_matrices = zeros(1, N+1);
F_j_matrices = zeros(1, obs_dim, N+1);
G_y_j = L_y + S_yoS_y/filter_cov(N+1);
C_jj = 1 - G_y_j*dt;
E_j_matrices(N+1) = C_jj;
F_j_matrices(:, :, N+1) = G_y_j*filter_cov(N+1)*L_x(:, N+1)'*S_xoS_x_inv*dt;

% Used for the text-based progress bar.
start_time = tic;

for j = N:-1:1

    % Text-based progress bar.
    progress_bar('Smoother Algorithm', N-j+1, N, start_time);

    % Calculation of the online smoother auxiliary matrices.
    G_y_j = L_y + S_yoS_y/filter_cov(j);
    C_jj = 1 - G_y_j*dt;
    E_j_matrices(j) = C_jj;
    F_j_matrices(:, :, j) = G_y_j*filter_cov(j)*L_x(:, j)'*S_xoS_x_inv*dt;

    % Auxiliary matrices for the posterior smoother mean and covariance updates.
    A_j = L_y;
    B_j = S_yoS_y;

    % Update the posterior smoother mean and posterior smoother covariance using 
    % the optimal nonlinear smoother state estimation backward equations for 
    % CGNSs; see Theorem 2.2 in Section 2.1.2 of the Supplementary Information 
    % in the original ACI paper, https://doi.org/10.1038/s41467-026-68568-0.
    mu = muT - (L_y*muT + f_y(j) - B_j/filter_cov(j)*(filter_mean(j) - muT))*dt;
    R = RT - ((A_j + B_j/filter_cov(j))*RT + RT*(A_j + B_j/filter_cov(j))' - B_j)*dt;

    % Alternative and equivalent discrete-time smoother update equations for 
    % CGNSs using the online smoother auxiliary matrices. See the 
    % martingale-free introduction to CGNSs paper for more details:
    %   ➤ https://doi.org/10.3390/e27010002
    % dx_obs = observed_state(:, j+1) - observed_state(:, j);
    % E_j = E_j_matrices(j);
    % F_j = F_j_matrices(:, :, j);
    % mu = filter_mean(j) ...
    %      + E_j*(muT - (1 + L_y*dt)*filter_mean(j) - f_y(j)*dt) ...
    %      + F_j*(dx_obs - (L_x(:, j)*filter_mean(j) + f_x(:, j))*dt);
    % R = filter_cov(j) ...
    %     + E_j*(RT*E_j' - (1 + L_y*dt)*filter_cov(j)) ...
    %     - F_j*L_x(:, j)*filter_cov(j)*dt;

    smoother_mean(j) = mu; muT = smoother_mean(j);
    smoother_cov(j) = R; RT = smoother_cov(j);

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%  PLOTTING FILTER AND SMOOTHER RESULTS  %%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Time series of the posterior filter and smoother Gaussian statistics of the
% latent candidate cause u after the conditional ACI precision masking (based
% on the chosen conditional causal relationship).
figure('WindowState', 'maximized');

plot(plot_time, u(plot_idx), 'b', LineWidth=1, DisplayName='Truth')
hold on
plot(plot_time, filter_mean(plot_idx), 'g', LineWidth=1, DisplayName='Filter')
plot(plot_time, smoother_mean(plot_idx), 'r', LineWidth=1, DisplayName='Smoother')
filter_upper = filter_mean(plot_idx) + 2*sqrt(filter_cov(plot_idx));
filter_lower = filter_mean(plot_idx) - 2*sqrt(filter_cov(plot_idx));
smoother_upper = smoother_mean(plot_idx) + 2*sqrt(smoother_cov(plot_idx));
smoother_lower = smoother_mean(plot_idx) - 2*sqrt(smoother_cov(plot_idx));
patch([plot_time, fliplr(plot_time)], [filter_lower, fliplr(filter_upper)], ...
      'g', FaceAlpha=0.2, LineStyle='none', DisplayName='±2Std Filter')
patch([plot_time, fliplr(plot_time)], [smoother_lower, fliplr(smoother_upper)], ...
      'r', FaceAlpha=0.2, LineStyle='none', DisplayName='±2Std Smoother')
xlabel('t')
ylabel('u')
title(sprintf('Time Series of u and of its Filter and Smoother Posterior Statistics (%s)', selected_forward_relationship_title))
legend(Location='best')
box on
grid on
fontsize(16, 'points')

% Comparison of the time-averaged low-order statistical diagnostics for the 
% posterior state estimates of u (filter and smoother after the conditional ACI 
% masking based on the chosen conditional causal relationship); normalised RMSE 
% (NRMSE) and Pearson correlation coefficient.
nrmse_filter = rmse(u(plot_idx), filter_mean(plot_idx))/std(u(plot_idx));
nrmse_smoother = rmse(u(plot_idx), smoother_mean(plot_idx))/std(u(plot_idx));
relative_nrmse_change = 100*(nrmse_filter - nrmse_smoother)/nrmse_filter;
fprintf('Relative percentage change in smoother NRMSE from filter NRMSE for u in %s = %0.2f%% (+ = decreased, better)\n', strrep(selected_forward_relationship_title, '\rightarrow', '→'), relative_nrmse_change);
corr_filter_matrix = corrcoef(u(plot_idx), filter_mean(plot_idx));
corr_smoother_matrix = corrcoef(u(plot_idx), smoother_mean(plot_idx));
corr_filter = corr_filter_matrix(1, 2);
corr_smoother = corr_smoother_matrix(1, 2);
relative_corr_change = corr_smoother - corr_filter;
fprintf('Difference/Δ in smoother correlation from filter correlation for u in %s = %0.2f (+ = increased, better)\n', strrep(selected_forward_relationship_title, '\rightarrow', '→'), relative_corr_change);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  ACI ANALYSIS  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% The topographic simulation is intentionally long so that the model displays
% multiple representative blocked/unblocked regime-switching episodes. As such, 
% while the filter and smoother are first computed on the full trajectory or
% simulation window, the subsequent more expensive online-smoother-based 
% conditional ACI and CIR calculations and analyses are restricted to the 
% selected regime-switching window of choice for each conditional causal 
% relationship based on the default random seed of rng(60). Since we do not run
% a full conditional ACI and CIR analysis on the entire simulation window, the
% chosen analysis window includes a buffer of time before and after the plotting
% window, as to accommodate for the fact that we will initiate the online
% smoother CGNS algorithm not from the start of the simulation but instead from
% a time instant usually much later than that. As a result, to account for this
% approach for computational efficiency, we add 10 time units before the period 
% that is plotted, time_start_plot, and 10 time units after it, time_end_plot. 
% Therefore, if for example we want to plot the period of 250 time units between
% 500–750, we should set:
%   • analysis_time_start = 490
%   • analysis_time_end = 760
if conditional_relationship_to_study == "u_to_psi_1_given_psi_2_psi_3"
    % Conditional causal relationship u(t) → ψ_1 | (ψ_2,ψ_3).
    % analysis_time_start = time_start_plot;
    % analysis_time_end = time_end_plot;
    analysis_time_start = 490;
    analysis_time_end = 760;
elseif conditional_relationship_to_study == "u_to_psi_2_given_psi_1_psi_3"
    % Conditional causal relationship u(t) → ψ_2 | (ψ_1,ψ_3).
    % analysis_time_start = time_start_plot;
    % analysis_time_end = time_end_plot;
    analysis_time_start = 1990;
    analysis_time_end = 2260;
elseif conditional_relationship_to_study == "u_to_psi_3_given_psi_1_psi_2"
    % Conditional causal relationship u(t) → ψ_3 | (ψ_1,ψ_2).
    % analysis_time_start = time_start_plot;
    % analysis_time_end = time_end_plot;
    analysis_time_start = 490;
    analysis_time_end = 760;
end
% Crop the full simulation to the buffered analysis window. The ±10 buffer is 
% handled by the plotting indices below; it is used only to properly: (a)
% initialise the conditional ACI and CIR calculations before the 
% displayed/plotted interval due to not starting from t=0 (the -10), and (b) to 
% avoid edge effects in the online smoother calculations due to saturation of 
% observational information close to the end of the plotted interval (the +10).
analysis_crop_end = min(analysis_time_end, T);
analysis_idx = round(analysis_time_start/dt)+1:round(analysis_crop_end/dt)+1;
time_start_plot = analysis_time_start + 10;
time_end_plot = analysis_time_end - 10;
% From here onward, plot_idx is "local" or "relative" and to be used on the 
% shortened "_s" arrays/variables below and analysis ACI and CIR arrays, while 
% plot_time keeps the original physical time values for the plotting axes.
plot_idx = round((time_start_plot - analysis_time_start)/dt)+1:round((time_end_plot - analysis_time_start)/dt)+1;
plot_time = analysis_time_start + (plot_idx - 1)*dt;

% Theoretically, since the partially-observed stochastic dynamical system 
% studied in this script is a real-valued CGNS, then the posterior filter and 
% smoother covariances should remain, almost surely over the space of 
% observable sample paths, finite, real-valued, symmetric, and positive 
% semi-definite (PSD) at all times (or positive definite (PD) at all times if 
% the filter covariance at the initial time t=0 is positive definite as well): 
%   ➤ https://doi.org/10.3390/e27010002
%   ➤ https://doi.org/10.1007/978-3-662-10028-8
% However, due to finite numerical floating-point precision and/or because of 
% discretisation errors (since we solve the continuous-time CGNS posterior 
% filter/smoother state estimation equations in discrete time using the 
% Euler-Maruyama method and a discretisation time step of dt=Δt), then the 
% produced posterior filter/smoother covariances may violate these mathematical
% properties at some time instants. This is especially true for stiff update 
% equations which might require very small time steps dt=Δt and for the smoother
% covariance, which is calculated backwards in time using the inverse of the
% filter covariance, and is therefore more prone to numerical instabilities. 
% Still, these violations are extremely rare and usually occur only at one or
% two time instants, while also being very negligible. Still, to avoid script
% errors of this type to terminate the execution of the code, we regularise the
% posterior filter and/or smoother covariances only when such a finite numerical
% instability makes them non-real, non-symmetric, or non-PSD, and before any of
% the relative-entropy-based ACI and CIR calculations. This is achieved through 
% a finite real-symmetric PD projection via a machine-scale eigenvalue or 
% variance lift on the posterior covariance only whenever it is necessary. Valid 
% posterior covariances over time remain unchanged. Also, for transparency and 
% as a diagnostic summary, a brief report of the instances of these corrections 
% and of any non-finite values is printed to the console for the user's 
% information; a non-finite covariance naturally raises a clear error because it 
% cannot be regularised without an intrusive intervention to the underlying
% mathematical, theoretical, and operational logic of the ACI and CIR framework.
filter_cov = shared_helper('regularise_posterior_covariance_history', filter_cov, dt, 'Filter');
smoother_cov = shared_helper('regularise_posterior_covariance_history', smoother_cov, dt, 'Smoother');

% Shortening all time-dependent variables of interest in the MATLAB workspace to 
% the period of interest (±10 time units added as mentioned at the start of this 
% section). We add '_s' to the names of these variables to denote this fact.
N_s = length(analysis_idx) - 1;
v_s = v(:, analysis_idx);
u_s = u(analysis_idx);
observed_state_s = observed_state(:, analysis_idx);
L_x_s = L_x(:, analysis_idx);
f_x_s = f_x(:, analysis_idx);
f_y_s = f_y(analysis_idx);
E_j_matrices_s = E_j_matrices(analysis_idx);
F_j_matrices_s = F_j_matrices(:, :, analysis_idx);
filter_mean_s = filter_mean(analysis_idx);
filter_cov_s = filter_cov(analysis_idx);
smoother_mean_s = smoother_mean(analysis_idx);
smoother_cov_s = smoother_cov(analysis_idx);

% Calculating the ACI metric for the selected conditional relationship at each
% time in the plotting window (after the ±10 buffer of the analysis window), 
% i.e. the relative entropy from the posterior smoother to the filter of u(t) 
% after the conditional ACI masking of the resolved non-target streamfunction 
% modes:
%     P(p_t^{s|(ψ_2,ψ_3)}(u|ψ_1), p_t^{f|(ψ_2,ψ_3)}(u|ψ_1)) (u(t) → ψ_1 | (ψ_2,ψ_3)),
%     P(p_t^{s|(ψ_1,ψ_3)}(u|ψ_2), p_t^{f|(ψ_1,ψ_3)}(u|ψ_2)) (u(t) → ψ_2 | (ψ_1,ψ_3)), or
%     P(p_t^{s|(ψ_1,ψ_2)}(u|ψ_3), p_t^{f|(ψ_1,ψ_2)}(u|ψ_3)) (u(t) → ψ_3 | (ψ_1,ψ_2)),
% which, due to the Gaussianity of these modified posterior distributions, all
% three of these divergences are given by the signal-dispersion formula; see 
% Appendix G of the paper.
signal_smoother_filter = 0.5*(smoother_mean_s(plot_idx) - filter_mean_s(plot_idx)).^2./filter_cov_s(plot_idx);
cov_ratio_smoother_filter = smoother_cov_s(plot_idx)./filter_cov_s(plot_idx);
dispersion_smoother_filter = 0.5*(cov_ratio_smoother_filter - log(cov_ratio_smoother_filter) - 1);
ACI_metric = signal_smoother_filter + dispersion_smoother_filter;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  FORWARD CIR  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Implementation of the fixed-lag online smoother for CGNSs; see Appendix G of 
% the paper and original CGNS online smoother paper for the theoretical and 
% implementation details:
%   ➤ https://doi.org/10.1007/s00332-026-10271-x

% The fixed-lag online smoother distributions, 
% p(u(t_j)|target(s<=t_n); conditioning), after the conditional ACI masking of 
% the resolved non-target streamfunction modes where the target is the selected 
% corresponding ψ_k-mode pair and the conditioning variables are the pairs 
% corresponding to the remaining two modes (ψ_{k'},ψ_{k''}) k≠k'≠k'', are needed 
% to evaluate the forward CIR metric (and by extension the subjective and
% objective forward CIRs) for the selected topographic model conditional 
% relationship as a function of the lagged observational time t_n<=T at each 
% fixed natural time t_j. In the following implementation, the relative entropy 
% from the complete smoother distribution p(u(t_j)|target(s<=t_N); conditioning) 
% to the lagged smoother distribution p(u(t_j)|target(s<=t_n); conditioning) is 
% calculated at each natural time t_j (in the analysis window) for all lagged 
% observational times t_j<=t_n<=t_N=T (where t_N=T=analysis_time_end),
%     P^j_n := P(p(u(t_j)|target(s<=t_N); conditioning), p(u(t_j)|target(s<=t_n); conditioning)),  
% where both posterior distributions are Gaussian for this CGNS. See Appendix G 
% of the paper for the background, notations, and details.

% The fixed-lag parameter is set equal to the total number of observations, 
% N = ⌈T/Δt⌉, such that at each time instant the full backward algorithm is 
% carried out. This is because each conditional ACI masked online smoother 
% distribution, p(u(t_j)|target(s<=t_n); conditioning), is needed for the 
% calculation of the subjective and objective forward CIRs; see Appendix G of 
% the paper. (N_s+1 due to the "initial" condition in the analysis window.)
fixed_lag = N_s+1;

% Saving the online smoother mean, online smoother covariance matrices, and 
% update matrices in a cell array where each row is another cell array with as 
% many columns as the cardinal number of the current row. Using such nested cell
% arrays efficiently simulates staggered arrays in MATLAB. This approach 
% efficiently preserves space in memory without defining unnecessarily large 
% high-order tensors to store the online smoother estimations and update 
% matrices. In these nested cell arrays, the first/parent index corresponds to 
% n∈{j,j+1,...,N}, for the current selected target streamfunction-mode
% observation ψ_k^n = ψ_k(t_n), while the second/child index corresponds to
% j∈{0,1,...,N}, for the time instant t_j at which we carry out the online
% smoother state estimation for u^j = u(t_j).
online_fixed_mean = cell(N_s+1, 1);
online_fixed_cov = cell(N_s+1, 1);
update_matrices_fixed = cell(N_s-1, 1);
for n = 1:(N_s-1)
    update_matrices_fixed{n} = zeros(1, n+1);
    online_fixed_mean{n} = zeros(1, n);
    online_fixed_cov{n} = zeros(1, n);
end
for n = N_s:N_s+1
    online_fixed_mean{n} = zeros(1, n);
    online_fixed_cov{n} = zeros(1, n);
end

% Need to do the first two observations manually.

% A single observation (n=1).
online_fixed_mean{1}(1) = filter_mean_s(1);
online_fixed_cov{1}(1) = filter_cov_s(1);

% Two observations (n=2).
online_fixed_mean{2}(2) = filter_mean_s(2);
online_fixed_cov{2}(2) = filter_cov_s(2);
if fixed_lag == 0

    online_fixed_mean{2}(1) = online_fixed_mean{1}(1);
    online_fixed_cov{2}(1) = online_fixed_cov{1}(1);

else

    dx_obs = observed_state_s(:, 2) - observed_state_s(:, 1);
    aux_vec = filter_mean_s(1) ...
              - E_j_matrices_s(1)*((1 + L_y*dt)*filter_mean_s(1) + f_y_s(1)*dt) ...
              + F_j_matrices_s(:, :, 1)*(dx_obs - (L_x_s(:, 1)*filter_mean_s(1) + f_x_s(:, 1))*dt);
    online_fixed_mean{2}(1) = E_j_matrices_s(1)*filter_mean_s(2) + aux_vec;
    aux_mat = filter_cov_s(1) ...
              - E_j_matrices_s(1)*(1 + L_y*dt)*filter_cov_s(1) ...
              - F_j_matrices_s(:, :, 1)*L_x_s(:, 1)*filter_cov_s(1)*dt;
    online_fixed_cov{2}(1) = E_j_matrices_s(1)*filter_cov_s(2)*E_j_matrices_s(1)' + aux_mat;

end

% Used for the text-based progress bar.
start_time = tic;

for n = 3:N_s+1

    % Text-based progress bar.
    progress_bar('Fixed-Lag Online Smoother Algorithm for Forward CIR', n-2, N_s-1, start_time);

    online_fixed_mean{n}(n) = filter_mean_s(n);
    online_fixed_cov{n}(n) = filter_cov_s(n);

    if fixed_lag == 0

        online_fixed_mean{n}(n-1) = online_fixed_mean{n-1}(n-1);
        online_fixed_cov{n}(n-1) = online_fixed_cov{n-1}(n-1);

    else

        dx_obs = observed_state_s(:, n) - observed_state_s(:, n-1);
        aux_vec = filter_mean_s(n-1) ...
                  - E_j_matrices_s(n-1)*((1 + L_y*dt)*filter_mean_s(n-1) + f_y_s(n-1)*dt) ...
                  + F_j_matrices_s(:, :, n-1)*(dx_obs - (L_x_s(:, n-1)*filter_mean_s(n-1) + f_x_s(:, n-1))*dt);
        online_fixed_mean{n}(n-1) = E_j_matrices_s(n-1)*filter_mean_s(n) + aux_vec;
        aux_mat = filter_cov_s(n-1) ...
                  - E_j_matrices_s(n-1)*(1 + L_y*dt)*filter_cov_s(n-1) ...
                  - F_j_matrices_s(:, :, n-1)*L_x_s(:, n-1)*filter_cov_s(n-1)*dt;
        online_fixed_cov{n}(n-1) = E_j_matrices_s(n-1)*filter_cov_s(n)*E_j_matrices_s(n-1)' + aux_mat;

    end

    for j = (n-1):-1:1

        if (1 <= j) && (j <= n-1-fixed_lag)

            online_fixed_mean{n}(j) = online_fixed_mean{n-1}(j);
            online_fixed_cov{n}(j) = online_fixed_cov{n-1}(j);

        elseif (n-fixed_lag <= j) && (j <= n-1)

            if j == n-1
                update_matrices_fixed{n-2}(n-1) = 1;
            elseif j == n-2
                update_matrices_fixed{n-2}(n-2) = E_j_matrices_s(n-2);
            else
                update_matrices_fixed{n-2}(j) = update_matrices_fixed{n-3}(j)*E_j_matrices_s(n-2);
            end
            online_mean_innovation = online_fixed_mean{n}(n-1) - filter_mean_s(n-1);
            online_cov_innovation = online_fixed_cov{n}(n-1) - filter_cov_s(n-1);
            online_fixed_mean{n}(j) = online_fixed_mean{n-1}(j) + update_matrices_fixed{n-2}(j)*online_mean_innovation;
            online_fixed_cov{n}(j) = online_fixed_cov{n-1}(j) + update_matrices_fixed{n-2}(j)*online_cov_innovation*update_matrices_fixed{n-2}(j)';

        end

    end

end

% Letting 10⁻⁶ <= ε <= 10¹ with a resolution of 513 points.
epsilon_resolution = 513;
lowest_order = -6;
highest_order = 1;
eps_ord_values = flip(linspace(lowest_order, highest_order, epsilon_resolution));
% Threshold values used when evaluating the subjective CIR lengths.
CIR_epsilon_values = 10.^eps_ord_values;
epsilon_axis_tick_values = unique([lowest_order:1:floor(highest_order), highest_order]);

% The following snippet uses a more adaptive mesh of ε instead of the purely 
% logarithmic one used in the above implementation, for a more realistic
% integration of the subjective CIRs over ε for obtaining the exact
% corresponding objective CIR length at each time.
% adaptive_point = -2;
% half_resolution = 250;
% eps_ord_values = unique([
%     flip(log10(linspace(10^adaptive_point, 10^highest_order, half_resolution))), ...
%     flip(linspace(lowest_order, adaptive_point, half_resolution))
% ], 'stable');

% Calculating the subjective and objective CIRs over the buffered analysis time
% interval of choice. The final plots display only the interior plotting window
% through the local plot_idx, while the 10-unit endpoint buffer prevents 
% observational information saturation near the displayed boundaries. Since the 
% "_s" arrays have already been cropped to the analysis window, these bounds use 
% local indices.
first_idx = 1;
target_last_idx = N_s + 1;
last_idx = target_last_idx;
calc_len = length(first_idx:last_idx);
plot_len = length(plot_idx);

% Calculating the subjective forward CIR length for the selected conditional
% relationship at each time t in the analysis interval and for various orders
% O(10⁻ᵏ) of ε values. The associated objective forward CIR length is also
% calculated using: (a) Its definition by integrating the respective subjective
% forward CIR length over ε and (b) its computationally efficient
% lower-bounding/underestimating approximation through the time integral formula
% of the forward CIR metric (specifically its L1-to-L∞ ratio). The theory behind
% the subjective and objective forward CIR length and the latter's approximation
% is given in Sections 2.3.2-2.3.3 of the paper, while the computational details
% for CGNSs are given in Appendix G.
forw_subjective_CIR = zeros(length(eps_ord_values), calc_len);
forw_approx_objective_CIR = zeros(1, calc_len);

% Forward CIR relative-entropy metric δ^f(T';t) (see Section 2.3.1 and 2.3.2 of
% the paper):
%     δ^f(T';t) := δ(t,T') = P(p(u(t)|target(s<=T); conditioning), p(u(t)|target(s<=T'); conditioning)),
% where the resolved non-target streamfunction modes have been conditionally 
% masked in the posterior distributions under the conditional ACI framework. 
% This metric is used to calculate the approximate objective forward CIR via a 
% time integral over the lagged observational time T' instead of integrating the 
% associated subjective forward CIR over ε as in the definition to get the exact 
% objective forward CIR length (as well as to calculate the subjective forward
% CIR itself). Using the notation from Appendix G of the paper, RE_n below 
% stores:
%     P^j_n = δ(t_j,t_n) = δ^f(t_n;t_j).
% The columns of the 1D RE_n vector correspond to the lagged observational time 
% T' indexed by t_n (i.e. n∈{j,j+1,...,last_idx}) and calculated at each natural 
% time t indexed by t_j (i.e. j∈{first_idx,first_idx+1,...,last_idx}, where 
% first_idx and last_idx are determined by the analysis interval), iterated over 
% in the loop below. Note that this forward CIR metric vector is calculated 
% regardless of whether calculate_and_plot_normalised_forward_CIR_metric = false, 
% since its values are required for computing the subjective forward CIRs, the 
% definition-based (exact) objective forward CIR, and its computationally 
% efficient objective approximation.
if calculate_and_plot_normalised_forward_CIR_metric
    % The optional normalised forward CIR metric heatmap cache retains only the 
    % requested displayed observational lag rows, with the rows indexed by the 
    % current-natural-time-centred lagged observational time T'-t, induced by 
    % the moving natural time t=t_j in the ACI and CIR analysis interval 
    % (j∈{first_idx, ..., last_idx}) and the lagged observational time T' 
    % ([obs]∈{j,...,last_idx}), and the columns indexed by the moving natural 
    % time t in the analysis interval. This approach avoids storing a full 
    % memory-heavy O(N²) CIR metric cache; specifically this retains only the 
    % portion of the forward CIR metric calculated at each natural time t=t_j in 
    % the loop below, under RE_n, that is necessary for plotting the normalised 
    % heatmap, leaving its calculated values unchanged and omitted lag rows as 
    % NaN. The computations of the displayed CIR metric values are unchanged by 
    % this convention. Cache columns retain only the t_j values in the plotting 
    % window defined by plot_idx; the full (±10 buffered) ACI and CIR analysis 
    % interval is still used for all forward CIR calculations, but it is not 
    % displayed.
    forw_lag_steps = min(round(lag_obs_time_end_plot/dt)+1, plot_len);
    % Not to be confused with the RE_n variable, which is the 1D vector of the 
    % forward CIR metric values at each natural time t=t_j in the analysis 
    % interval, iterated over in the loop below; see the comments above for more 
    % details. Essentially, this cache stores the RE_n values at each natural 
    % time t=t_j in the analysis interval and only for the retained lagged 
    % observational time rows chosen by the user through lag_obs_time_end_plot, 
    % with the omitted lag rows set to NaN.
    forw_RE_metric = nan(forw_lag_steps, plot_len);
end
max_forw_RE_metric = zeros(1, calc_len);

% Used for the text-based progress bar.
start_time = tic;

for j = first_idx:last_idx

    % Text-based progress bar.
    progress_bar('Calculation of the Forward CIRs', j-first_idx+1, calc_len, start_time);

    % Calculating and storing P^j_n over n∈{j,j+1,...,last_idx} for a fixed
    % j∈{first_idx,first_idx+1,...,last_idx}.
    RE_n = zeros(1, length(j:last_idx));
    for obs = j:last_idx
        cov_ratio = online_fixed_cov{end}(j)/online_fixed_cov{obs}(j);
        if ~isreal(cov_ratio) || ~isfinite(cov_ratio) || cov_ratio <= 0
            error('FBCIR:InvalidCovarianceRatio', 'The covariance ratio for calculating the forward CIR metric and lengths is invalid at natural time index %d and lagged observational time index %d.', j, obs)
        end
        RE_n(obs-j+1) = 0.5*(online_fixed_mean{end}(j) - online_fixed_mean{obs}(j))^2/online_fixed_cov{obs}(j) ...
                        + 0.5*(cov_ratio - log(cov_ratio) - 1);
    end
    % Store the forward CIR metric row and its maximum for the current natural
    % time t_j; the maximum is reused for objective forward CIR normalisation 
    % and for the optional normalised forward CIR metric heatmap.
    if calculate_and_plot_normalised_forward_CIR_metric && j >= plot_idx(1) && j <= plot_idx(end)
        forw_lag_cache_len = min(forw_lag_steps, length(RE_n));
        forw_RE_metric(1:forw_lag_cache_len, j-plot_idx(1)+1) = RE_n(1:forw_lag_cache_len);
    end
    max_forw_RE_metric(j-first_idx+1) = max(RE_n);

    % If the maximum is essentially zero, corresponding to a non-causal 
    % relationship at this time, then do not calculate the CIR and set
    % equal to 0 instead (to avoid operationally inflated CIR values
    % due to the normalisation in the objective CIR approximation and
    % to numerical precision errors).
    if max(RE_n) > RE_metric_threshold
        % Efficient objective forward CIR approximation. It is a lower-bound
        % approximation in general and becomes exact under the monotonicity
        % condition for the forward CIR metric described in the paper.

        % Estimation of the forward CIR metric's integral using the 
        % L1 grid-function norm from Appendix G of the paper since we deal with
        % discrete-time quantities with the fixed-lag CGNS online smoother.
        forw_approx_objective_CIR(j-first_idx+1) = sum(RE_n)*dt/max(RE_n);

        % Smooth quadrature: Estimation of the forward CIR metric's integral 
        % using a composite trapezoidal rule.
        % forw_approx_objective_CIR(j-first_idx+1) = trapz(RE_n)*dt/max(RE_n);

        % Smoother quadrature: Estimation of the forward CIR metric's integral 
        % using a composite Simpson's 1/3 rule.
        % forw_approx_objective_CIR(j-first_idx+1) = simps(RE_n)*dt/max(RE_n);
    else
        forw_approx_objective_CIR(j-first_idx+1) = 0;
    end

    % Calculation of the subjective forward CIR lengths for all ε values. The
    % reverse cumulative maximum makes each threshold crossing equivalent to
    % find(RE_n > ε, 1, 'last') without repeatedly scanning the full row.

    % Indexing convention: RE_n(1) corresponds to T'=t_j, so subj_CIR_idx counts
    % the retained grid samples up to the last ε-threshold exceedance in 
    % (t_j,T]. Multiplying by Δt (dt) follows the L1 grid-function norm 
    % convention outlined in Appendix G of the paper due to the discrete-time 
    % implementation adopted in the code, matching the dt*sum(...) L1 
    % grid-function norm in the computationally efficient objective 
    % approximation above. An interval-endpoint convention ([t_j,T]) could be 
    % used instead with max(subj_CIR_idx-1, 0)*dt, such that an exceedance only 
    % at T'=t_j has zero length; still, we keep the grid-function norm 
    % convention for consistency with the discrete-time objective forward CIR 
    % approximation.
    tail_max_RE = cummax(RE_n, 'reverse');
    subj_CIR_idx = zeros(length(eps_ord_values), 1);
    last_exceedance_idx = 0;
    for eps_idx = 1:length(eps_ord_values)
        while (last_exceedance_idx < length(tail_max_RE)) && ...
              (tail_max_RE(last_exceedance_idx+1) > CIR_epsilon_values(eps_idx))
            last_exceedance_idx = last_exceedance_idx + 1;
        end
        subj_CIR_idx(eps_idx) = last_exceedance_idx;
    end
    forw_subjective_CIR(:, j-first_idx+1) = subj_CIR_idx*dt;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  NOTE  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% When choosing a sufficiently large epsilon_resolution and a sufficiently large 
% k where 10⁻ᵏ ≤ ε, then the exact objective CIR at each time tⱼ can be 
% calculated through the definition by averaging the corresponding subjective 
% CIR over ε via a numerical quadrature method using the following command (the 
% flip operations are needed to put the ε (see eps_ord_values variable) interval 
% in ascending order):

% Estimation of the integral using a composite trapezoidal rule (a mask using 
% RE_metric_threshold, like the one utilised below and in the approximate 
% objective CIR calculation, can be considered to avoid operationally inflated 
% CIR values in the following due to the normalisation by the maxima).
% forw_defn_objective_CIR = trapz(10.^flip(eps_ord_values), flipud(forw_subjective_CIR), 1)./max_forw_RE_metric;

% Estimation of the integral using a composite Simpson's 1/3 rule for better
% accuracy. The same RE_metric_threshold convention used in the approximate 
% objective CIR calculation is applied below before normalisation of this 
% definition-based/exact length by the maxima, so as to avoid operationally 
% inflated CIR values.
forw_RE_metric_mask = max_forw_RE_metric > RE_metric_threshold;
if calculate_and_plot_exact_objective_forward_CIR
    forw_defn_objective_CIR = simps(10.^flip(eps_ord_values), flipud(forw_subjective_CIR), 1);
    forw_defn_objective_CIR(~forw_RE_metric_mask) = 0;
    forw_defn_objective_CIR(forw_RE_metric_mask) = forw_defn_objective_CIR(forw_RE_metric_mask)./max_forw_RE_metric(forw_RE_metric_mask);
end

% Here, by "exact", we mean "definition-based" as opposed to 
% "approximation-based" (the latter being the computationally efficient 
% objective forward CIR approximation), since numerical quadrature with a 
% truncated ε interval is still used for the integral, which is sufficiently 
% accurate for a large enough ε resolution and coverage.

% The fixed-lag online smoother history is no longer needed after all forward
% CIR metric and objective/subjective CIR-length calculations are complete.
% Clear it before allocating the adaptive-lag history to reduce peak memory use.
clear online_fixed_mean online_fixed_cov update_matrices_fixed

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  BACKWARD CIR  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Implementation of the adaptive-lag online smoother for CGNSs; see Appendix G 
% of the paper and original CGNS online smoother paper for the theoretical and 
% implementation details:
%   ➤ https://doi.org/10.1007/s00332-026-10271-x

% The adaptive-lag online smoother distributions, 
% p^{upd}(u(t_j)|target(s<=t_N); conditioning), obtained from updating 
% p^{lag}(u(t_j)|target(s<=t_{N-1}); conditioning) due to the newly observed 
% effect target(t_N) = target(T) using the online smoother's information gain 
% criterion (see the original CGNS online smoother paper and Appendix G of the 
% paper for context here), as well as the latter lagged distributions, after the 
% conditional ACI masking of the resolved non-target streamfunction modes where 
% the target is the selected corresponding ψ_k-mode pair and the conditioning 
% variables are the pairs corresponding to the remaining two modes 
% (ψ_{k'},ψ_{k''}) k≠k'≠k'', are needed to evaluate the (complete) backward CIR 
% metric (and by extension the subjective and objective backward CIRs) as a 
% function of natural time t_j<=T at each observational time t_N=T. In the 
% following implementation, the relative entropy from the updated adaptive-lag 
% online smoother distribution p^{upd}(u(t_j)|target(s<=t_N); conditioning) to 
% the lagged online smoother distribution 
% p^{lag}(u(t_j)|target(s<=t_{N-1}); conditioning) is calculated at each 
% observational time t_N=T (where t_N=T is an arbitrary observational time in 
% the analysis window) for all natural times (analysis_time_start<=)t_j<=T,
%     P^j_T := P(p^{upd}(u(t_j)|target(s<=t_N); conditioning), p^{lag}(u(t_j)|target(s<=t_{N-1}); conditioning)), 
% where both posterior distributions are Gaussian for this CGNS; note how using
% the adaptive-lag online smoother distributions going from target(t_{N-1}) to 
% target(t_N) is approximating the limit of complete information incorporation 
% for the complete backward CIR metric, from the theory of the backward CIR in 
% Section 2.3.4 of the paper. See Appendix G of the paper for the background, 
% notations, and details.

% While theoretically an upper-lag bound of N = ⌈T/Δt⌉ (for each observational 
% time T; not to be confused with the terminal simulation time), lag_bound = N, 
% should be used to make sure the adaptive lag (and by extension the backward 
% CIR lengths) are fully captured and not prematurely truncated, practically a 
% much smaller lag bound is sufficient and can be used due to the chaotic nature 
% of the system to reduce the computational burden of the backward CIR algorithm 
% (since new observations affect the Bayesian state estimation of the unobserved 
% variables for a finite and relatively short interval in the past). When the 
% t=0 baseline falls outside this shortened lag window, the earliest retained 
% lag (i.e. closest to t=0) is used as the finite-memory approximation of the 
% baseline term in the centred (complete) backward CIR metric. Still, for 
% consistency with the results of the paper, we use the full lag_bound of N 
% (although lag_bound = round(3/dt) to round(4/dt) has been shown to be 
% sufficient during testing).
lag_bound = N_s;

% Saving the online smoother mean, online smoother covariance matrices, and 
% update matrices in a cell array where each row is another cell array with as 
% many columns as the cardinal number of the current row. Using such nested cell
% arrays efficiently simulates staggered arrays in MATLAB. This approach 
% efficiently preserves space in memory without defining unnecessarily large 
% high-order tensors to store the online smoother estimations and update 
% matrices. In these nested cell arrays, the first/parent index corresponds to 
% n∈{j,j+1,...,N}, for the current selected target streamfunction-mode
% observation ψ_k^N = ψ_k(t_N) = ψ_k(T), while the second/child index
% corresponds to j∈{0,1,...,N}, for the time instant t_j at which we carry out
% the online smoother state estimation for u^j = u(t_j).
online_adapt_mean = cell(N_s+1, 1);
online_adapt_cov = cell(N_s+1, 1);
update_matrices_adapt = cell(N_s-1, 1);
for n = 1:(N_s-1)
    update_matrices_adapt{n} = zeros(1, n+1);
    online_adapt_mean{n} = zeros(1, n);
    online_adapt_cov{n} = zeros(1, n);
end
for n = N_s:N_s+1
    online_adapt_mean{n} = zeros(1, n);
    online_adapt_cov{n} = zeros(1, n);
end

% Need to do the first two observations manually.

% A single observation (n=1).
online_adapt_mean{1}(1) = filter_mean_s(1);
online_adapt_cov{1}(1) = filter_cov_s(1);

% Two observations (n=2).
online_adapt_mean{2}(2) = filter_mean_s(2);
online_adapt_cov{2}(2) = filter_cov_s(2);
dx_obs = observed_state_s(:, 2) - observed_state_s(:, 1);
aux_vec = filter_mean_s(1) ...
          - E_j_matrices_s(1)*((1 + L_y*dt)*filter_mean_s(1) + f_y_s(1)*dt) ...
          + F_j_matrices_s(:, :, 1)*(dx_obs - (L_x_s(:, 1)*filter_mean_s(1) + f_x_s(:, 1))*dt);
online_adapt_mean{2}(1) = E_j_matrices_s(1)*filter_mean_s(2) + aux_vec;
aux_mat = filter_cov_s(1) ...
          - E_j_matrices_s(1)*(1 + L_y*dt)*filter_cov_s(1) ...
          - F_j_matrices_s(:, :, 1)*L_x_s(:, 1)*filter_cov_s(1)*dt;
online_adapt_cov{2}(1) = E_j_matrices_s(1)*filter_cov_s(2)*E_j_matrices_s(1)' + aux_mat;

% Calculating the subjective and objective backward CIRs over the analysis time 
% interval of choice. Importantly, due to the nature of the backward CIR theory, 
% unlike its forward counterpart, everything can be computed efficiently in the
% same loop in an online/real-time manner: The adaptive-lag CGNS online 
% smoother, the (complete) backward CIR metric, and the subjective and objective 
% backward CIR lengths (both exact and approximate for the latter). Also, unlike 
% in the forward CIR calculations, no lookahead in observational time is added 
% here: At each observation time T=t_N, the backward metric only uses the 
% retained natural-time window before T, with its maximum length controlled by 
% lag_bound. So:
% back_first_idx = first_idx;
% back_last_idx = target_last_idx;
back_plot_len = length(first_idx:target_last_idx);

% Calculating the subjective backward CIR length for the selected conditional
% relationship at each observational time T in the analysis interval, for the
% same O(10⁻ᵏ) orders of ε values as in the forward CIR implementation. The
% associated objective backward CIR length is also calculated using: (a) Its
% definition by integrating the respective subjective backward CIR length over ε
% and (b) its computationally efficient upper-bounding/overestimating 
% approximation through the time integral formula of the complete backward CIR 
% metric (specifically its L1-to-L∞ ratio). The theory behind the subjective and 
% objective backward CIR length and the latter's approximation is given in 
% Sections 2.3.4-2.3.6 of the paper, while the computational details for CGNSs 
% are given in Appendix G.
back_subjective_CIR = zeros(length(eps_ord_values), back_plot_len);
back_approx_objective_CIR = zeros(1, back_plot_len);

% Complete backward CIR relative-entropy metric δ^b(t;T) (see Sections
% 2.3.4-2.3.5 of the paper):
%     δ^b(t;T) := |δ(t,T') - δ(0,T')| as T' → T^-,
%               = |P(p^{upd}(u(t)|target(s<=T); conditioning), p^{lag}(u(t)|target(s<=T-Δt); conditioning))
%                  - P(p^{upd}(u(0)|target(s<=T); conditioning), p^{lag}(u(0)|target(s<=T-Δt); conditioning))| as Δt → 0^+,
% where the resolved non-target streamfunction modes have been conditionally 
% masked in the posterior distributions under the conditional ACI framework. As 
% discussed in Appendix G of the paper, in practice, this quantity is 
% approximated in discrete time by the adaptive-lag online smoother update from 
% t_{N-1} to t_N=T for each arbitrary observational time T in the simulated 
% interval. This metric is used to calculate the approximate objective backward
% CIR via a time integral over the natural time t instead of integrating the
% associated subjective backward CIR over ε as in the definition to get the 
% exact objective backward CIR length (as well as to calculate the subjective 
% backward CIR itself). Using the notation from Appendix G of the paper, 
% back_RE_metric below stores the uncentred increments P^j_T,
%     P^j_T ≈ lim_{T'→T^-} δ(t_j,T'),
% over the retained natural-time window (shortened by lag_bound), approximating
% the limit of complete information incorporation lim_{T'→T^-} δ(t_j,T') for
% small enough Δt (observational time-step difference between target(t_{N-1})
% and target(t_N), assumed uniform throughout for simplicity). Centring
% back_RE_metric against its earliest retained lag gives complete_back_RE_metric
% (based on lag_bound), we get:
%     |P^j_T - P^{earliest retained j closer to t=0}_T| ≈ |P^j_T - P^0_T|
%                                                       ≈ lim_{T'→T^-} δ^b(t_j;T')
%                                                       = lim_{Δt→0^+} δ^b(t_j;T-Δt).
% The columns of the 1D complete_back_RE_metric vector correspond to the natural 
% time t indexed by t_j (i.e. j∈{T-lag_bound,...,T}) and calculated at each 
% observational time T=t_N in the simulated interval, iterated over in the loop 
% below. This lag-truncated approximation to |P^j_T - P^0_T| approaches the 
% exact value at each observational time T whenever the retained natural-time 
% window still reaches t=0 based on the lag_bound. Note that this complete
% backward CIR metric vector is calculated regardless of whether
% calculate_and_plot_normalised_backward_CIR_metric = false, since its values 
% are required for computing the subjective backward CIRs, the definition-based 
% (exact) objective backward CIR, and its computationally efficient objective 
% approximation.
if calculate_and_plot_normalised_backward_CIR_metric
    % The optional normalised complete backward CIR metric heatmap cache retains 
    % only the requested displayed backward lag rows, with the rows indexed by 
    % the natural-time-centred, current-observational-time-based backward lag 
    % T-t, induced by the moving observation time T=t_N in the analysis interval 
    % (T∈[analysis_time_start,analysis_time_end]) and the retained natural time 
    % t=t_j (j∈{T-lag_bound,...,T} or j∈{first_idx,first_idx+1,...,last_idx}, 
    % whatever is smaller, where first_idx and last_idx are determined by the 
    % analysis interval), and the columns indexed by the moving observational 
    % time t_N=T in the analysis window. This approach avoids storing a full 
    % memory-heavy O(N²) CIR metric cache; specifically, this retains only the 
    % portion of the complete backward CIR metric calculated at each 
    % observational time T=t_N in the loop below, under complete_back_RE_metric, 
    % that is necessary for plotting the normalised heatmap, leaving its 
    % calculated values unchanged and omitted lag rows as NaN. The computations 
    % of the displayed CIR metric values are unchanged by this convention.
    % Cache columns retain only the T values in plot_idx; back_plot_len still 
    % governs the complete backward CIR metric and its normalisation over the
    % full analysis interval. Cache columns also preserve the original available 
    % backward-lag bound, as well as the amount of user-requested lag rows for 
    % optimal display.
    back_lag_steps = min(round(back_lag_time_end_plot/dt)+1, min(lag_bound+1, back_plot_len));
    % Not to be confused with the complete_back_RE_metric variable, which is the 
    % 1D vector of the complete backward CIR metric values at each observational 
    % time T=t_N in the simulated interval, iterated over in the loop below; see 
    % the comments above for more details. Essentially, this cache stores the
    % complete_back_RE_metric values at each observational time T=t_N in the 
    % analysis interval and only for the retained backward lag rows chosen by 
    % the user through back_lag_time_end_plot, with the omitted lag rows set 
    % to NaN.
    back_complete_RE_metric = nan(back_lag_steps, plot_len);
end
back_max_RE_metric = zeros(1, back_plot_len);

% Used for the text-based progress bar.
start_time = tic;

for n = 3:N_s+1

    % Text-based progress bar.
    progress_bar('Adaptive-Lag Online Smoother Algorithm and Calculation of the Backward CIRs', n-2, N_s-1, start_time);

    online_adapt_mean{n}(n) = filter_mean_s(n);
    online_adapt_cov{n}(n) = filter_cov_s(n);

    dx_obs = observed_state_s(:, n) - observed_state_s(:, n-1);
    aux_vec = filter_mean_s(n-1) ...
              - E_j_matrices_s(n-1)*((1 + L_y*dt)*filter_mean_s(n-1) + f_y_s(n-1)*dt) ...
              + F_j_matrices_s(:, :, n-1)*(dx_obs - (L_x_s(:, n-1)*filter_mean_s(n-1) + f_x_s(:, n-1))*dt);
    online_adapt_mean{n}(n-1) = E_j_matrices_s(n-1)*filter_mean_s(n) + aux_vec;
    aux_mat = filter_cov_s(n-1) ...
              - E_j_matrices_s(n-1)*(1 + L_y*dt)*filter_cov_s(n-1) ...
              - F_j_matrices_s(:, :, n-1)*L_x_s(:, n-1)*filter_cov_s(n-1)*dt;
    online_adapt_cov{n}(n-1) = E_j_matrices_s(n-1)*filter_cov_s(n)*E_j_matrices_s(n-1)' + aux_mat;

    online_mean_innovation = online_adapt_mean{n}(n-1) - filter_mean_s(n-1);
    online_cov_innovation = online_adapt_cov{n}(n-1) - filter_cov_s(n-1);

    first_lagged_idx = max((n-1)-lag_bound, 1);
    lag_window_len = (n-1) - first_lagged_idx + 1;
    back_RE_metric = zeros(1, lag_window_len);
    for t = (n-1):-1:first_lagged_idx
        if t == n-1
            update_matrices_adapt{n-2}(n-1) = 1;
        elseif t == n-2
            update_matrices_adapt{n-2}(n-2) = E_j_matrices_s(n-2);
        else
            update_matrices_adapt{n-2}(t) = update_matrices_adapt{n-3}(t)*E_j_matrices_s(n-2);
        end

        % Calculating the information gain criterion for the adaptive-lag online 
        % smoother update from t_{N-1} to t_N=T for each retained natural time 
        % t_j∈{t_{N-1}-lag_bound,...,t_{N-1}}.
        mean_diff = update_matrices_adapt{n-2}(t)*online_mean_innovation;
        cov_ratio_temp = 1 ... 
                         + (update_matrices_adapt{n-2}(t)*online_cov_innovation*update_matrices_adapt{n-2}(t)')/online_adapt_cov{n-1}(t);
        signal_temp = 0.5*mean_diff'*(online_adapt_cov{n-1}(t) \ mean_diff);
        if ~isreal(cov_ratio_temp) || ~isfinite(cov_ratio_temp) || cov_ratio_temp <= 0
            error('FBCIR:InvalidCovarianceRatio', 'The covariance ratio for calculating the complete backward CIR metric and lengths is invalid at natural time index %d and observational time index %d.', t, n)
        end
        dispersion_temp = 0.5*(cov_ratio_temp - log(cov_ratio_temp) - 1);
        lag_local_idx = t - first_lagged_idx + 1;
        back_RE_metric(lag_local_idx) = signal_temp + dispersion_temp;
    end

    % Complete backward CIR metric approximation at observation time t_N=T. The
    % subtraction by the earliest retained lag approximates the t=0 baseline
    % information deficit in the shortened-lag implementation above; see
    % Appendix G of the paper and the original online smoother paper
    % (https://doi.org/10.1007/s00332-026-10271-x) for more information.
    complete_back_RE_metric = abs(back_RE_metric - back_RE_metric(1));
    max_back_metric = max(complete_back_RE_metric);

    % If the maximum is essentially zero, corresponding to a non-causal
    % relationship at this time, then do not calculate the CIR and set
    % equal to 0 instead (to avoid operationally inflated CIR values
    % due to the normalisation in the objective CIR approximation and
    % to numerical precision errors).
    if max_back_metric > RE_metric_threshold
        % Efficient objective backward CIR approximation. It is an upper-bound
        % approximation in general and becomes exact under the monotonicity
        % condition for the complete backward CIR metric described in the paper.

        % Estimation of the complete backward CIR metric's integral using the
        % L1 grid-function norm from Appendix G of the paper since we deal with
        % discrete-time quantities with the adaptive-lag CGNS online smoother.
        adaptive_approx_objective_backward_CIR_n = sum(complete_back_RE_metric)*dt/max_back_metric;

        % Smooth quadrature: Estimation of the complete backward CIR metric's
        % integral using a composite trapezoidal rule.
        % adaptive_approx_objective_backward_CIR_n = trapz(complete_back_RE_metric)*dt/max_back_metric;

        % Smoother quadrature: Estimation of the complete backward CIR metric's
        % integral using a composite Simpson's 1/3 rule.
        % adaptive_approx_objective_backward_CIR_n = simps(complete_back_RE_metric)*dt/max_back_metric;

        % Number of steps to update back in time for the adaptive-lag CGNS
        % online smoother due to the new target streamfunction-mode observation 
        % target(t_N) = target(T).
        adaptive_lag_steps = min(ceil(adaptive_approx_objective_backward_CIR_n/dt), n-1);
    else
        adaptive_approx_objective_backward_CIR_n = 0;
        adaptive_lag_steps = 0;
    end

    if (first_idx <= n) && (n <= target_last_idx)
        % Map the local observation index n (corresponding to an arbitrary
        % t_N = T in the buffered analysis window) to its storage column and
        % store the complete backward CIR maximum and efficient objective
        % backward CIR approximation for normalisation and plotting later on.
        back_plot_idx = n - first_idx + 1;
        back_max_RE_metric(back_plot_idx) = max_back_metric;
        back_approx_objective_CIR(back_plot_idx) = adaptive_approx_objective_backward_CIR_n;

        % Calculation of the subjective backward CIR lengths for all ε values.
        % The centred backward CIR metric is ordered from the earliest retained
        % natural time up to T-Δt = T-dt; the first threshold exceedance
        % determines how far back from T the attributable interval extends and,
        % by extension, which state estimation updates in the adaptive-lag
        % online smoother possess significant information gain due to observing
        % target(t_N) = target(T). The prefix cumulative maximum makes each
        % threshold crossing equivalent to find(complete_back_RE_metric > ε, 1, 'first') 
        % without repeatedly scanning the full retained lag window.
        
        % Indexing convention: complete_back_RE_metric(end) corresponds to T-Δt,
        % the lagged online smoother endpoint used to approximate the limit of
        % complete information, T'→T^-, through the adaptive-lag online smoother
        % update from T-Δt to T due to the newly obtained target observation
        % target(t_N) = target(T). Therefore, subj_CIR_idx counts grid intervals 
        % from the first ε-threshold exceedance to [0,T-Δt]. A 
        % terminal-observation ([0,t_N=T]) convention could be used instead with 
        % (subj_CIR_idx+1)*dt, such that we measure the lag directly to T; 
        % still, we keep the T-Δt/grid-function convention because Appendix G of 
        % the paper defines the complete backward CIR metric through this lagged 
        % online smoother update and uses an L1 grid-function norm-based sum for 
        % the computationally efficient objective backward CIR approximation due 
        % to the discrete-time formulation adopted in the code.
        prefix_max_back_RE = cummax(complete_back_RE_metric);
        subj_CIR_idx = zeros(length(eps_ord_values), 1);
        first_exceedance_idx = 1;
        for eps_idx = length(eps_ord_values):-1:1
            while (first_exceedance_idx <= length(prefix_max_back_RE)) && ...
                  (prefix_max_back_RE(first_exceedance_idx) <= CIR_epsilon_values(eps_idx))
                first_exceedance_idx = first_exceedance_idx + 1;
            end

            if first_exceedance_idx <= length(prefix_max_back_RE)
                subj_CIR_idx(eps_idx) = length(prefix_max_back_RE) - first_exceedance_idx;
            end
        end
        back_subjective_CIR(:, back_plot_idx) = subj_CIR_idx*dt;

        if calculate_and_plot_normalised_backward_CIR_metric && n >= plot_idx(1) && n <= plot_idx(end)
            % Store the normalised complete backward CIR metric's numerator on
            % a backward-lag grid for the optional heatmap over (T,T-t).
            natural_idx = first_lagged_idx:(n-1);
            plot_nat_mask = (natural_idx >= first_idx) & (natural_idx <= target_last_idx);
            lag_plot_rows = n - natural_idx(plot_nat_mask);
            metric_values = complete_back_RE_metric(plot_nat_mask);
            lag_plot_mask = lag_plot_rows <= back_lag_steps;
            back_complete_RE_metric(lag_plot_rows(lag_plot_mask), n-plot_idx(1)+1) = metric_values(lag_plot_mask);
        end
    end

    for j = (n-1):-1:1
        if (1 <= j) && (j <= n-1-adaptive_lag_steps)
            online_adapt_mean{n}(j) = online_adapt_mean{n-1}(j);
            online_adapt_cov{n}(j) = online_adapt_cov{n-1}(j);
        elseif (n-adaptive_lag_steps <= j) && (j <= n-1)
            online_adapt_mean{n}(j) = online_adapt_mean{n-1}(j) + update_matrices_adapt{n-2}(j)*online_mean_innovation;
            online_adapt_cov{n}(j) = online_adapt_cov{n-1}(j) + update_matrices_adapt{n-2}(j)*online_cov_innovation*update_matrices_adapt{n-2}(j);
        end
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  NOTE  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% As in the forward case, the exact objective backward CIR is calculated
% through the definition by averaging the corresponding subjective backward CIR
% over ε. Here, both the definition-based value and the efficient approximation
% are computed for the same lag-truncated backward CIR metric. Here, by "exact",
% we mean "definition-based" as opposed to "approximation-based" (the latter 
% being the computationally efficient objective backward CIR approximation), 
% since numerical quadrature with a truncated ε interval is still used for the
% integral, which is sufficiently accurate for a large enough ε resolution and 
% coverage.

% When choosing a sufficiently large epsilon_resolution and a sufficiently large 
% k where 10⁻ᵏ ≤ ε, then the objective CIR at each time tⱼ can be calculated 
% through the definition by averaging the corresponding subjective CIR over ε 
% via a numerical quadrature method using the following command (the flip 
% operations are needed to put the ε (see eps_ord_values variable) interval in 
% ascending order):

% Estimation of the integral using a composite trapezoidal rule (a mask using 
% RE_metric_threshold, like the one utilised below and in the approximate 
% objective CIR calculation, can be considered to avoid operationally inflated 
% CIR values in the following due to the normalisation by the maxima).
% back_defn_objective_CIR = trapz(10.^flip(eps_ord_values), flipud(back_subjective_CIR), 1)./back_max_RE_metric;

% Estimation of the integral using a composite Simpson's 1/3 rule for better
% accuracy. The same RE_metric_threshold convention used in the approximate 
% objective CIR calculation is applied below before normalisation of this 
% definition-based/exact length by the maxima, so as to avoid operationally 
% inflated CIR values.
back_RE_metric_mask = back_max_RE_metric > RE_metric_threshold;
if calculate_and_plot_exact_objective_backward_CIR
    back_defn_objective_CIR = simps(10.^flip(eps_ord_values), flipud(back_subjective_CIR), 1);
    back_defn_objective_CIR(~back_RE_metric_mask) = 0;
    back_defn_objective_CIR(back_RE_metric_mask) = back_defn_objective_CIR(back_RE_metric_mask)./back_max_RE_metric(back_RE_metric_mask);
end

% The adaptive-lag online smoother history is no longer needed after all 
% backward CIR metric and objective/subjective CIR-length calculations are 
% complete. Clear it before plotting to reduce memory use.
clear online_adapt_mean online_adapt_cov update_matrices_adapt

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%  PLOTTING ACI AND CIR ANALYSIS RESULTS  %%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Time series of the ACI metric, heatmap of the subjective forward CIR length
% over time and ε, and time series of the computationally efficient approximate 
% objective forward CIR length for the selected topographic model conditional 
% causal relationship.
figure('WindowState', 'maximized');

subplot(3, 1, 1)
plot(plot_time, ACI_metric, 'k', LineWidth=1.5)
title(sprintf('ACI Metric for %s', selected_forward_relationship_title))
xlabel('t')
ylabel('Relative Entropy')
box on
grid on
fontsize(16, 'points')

subplot(3, 1, 2)
xx = plot_time;
yy = eps_ord_values;
[X, Y] = meshgrid(xx, yy);
pcolor(X, Y, log10(forw_subjective_CIR(:, plot_idx)));
shading interp
colormap("jet")
clim([-2.5, 1.5])
cb = colorbar('eastoutside', Ticks=-2.5:0.5:1.5, TickLabels=arrayfun(@(x) sprintf('10^{%.1f}', x), -2.5:0.5:1.5, 'UniformOutput', false));
cb.Position(1) = cb.Position(1) + 0.1;
cb.Position(3) = 0.015;
ylim([lowest_order, highest_order])
set(gca, 'YDir','reverse')
title(sprintf('Subjective Forward CIR Length for %s (Logarithmic Scale)', selected_forward_relationship_title))
xlabel('t (Natural Time)')
ylabel('ε (Relative Entropy Threshold)')
yticks(epsilon_axis_tick_values)
yticklabels(arrayfun(@(x) sprintf('10^{%g}', x), epsilon_axis_tick_values, 'UniformOutput', false))
fontsize(16, 'points')

subplot(3, 1, 3)
plot(plot_time, forw_approx_objective_CIR(plot_idx), 'Color', [0.850 0.325 0.098], LineWidth=1.5)
xlim([time_start_plot, time_end_plot])
title(sprintf('Approximate Objective Forward CIR Length for %s', selected_forward_relationship_title))
xlabel('t')
ylabel('Forward CIR Length')
set(gca,'XGrid', 'on', 'YGrid', 'off')
box on
grid on
fontsize(16, 'points')

% Comparison of the time series of the exact objective forward CIR, calculated 
% via the ε-average definition of the subjective forward CIR, and its 
% computationally efficient lower-bounding approximation.
if calculate_and_plot_exact_objective_forward_CIR

figure('WindowState', 'maximized');
plot(plot_time, forw_approx_objective_CIR(plot_idx), 'Color', [0.850 0.325 0.098], LineWidth=1.5)
hold on
plot(plot_time, forw_defn_objective_CIR(plot_idx), 'k--', LineWidth=1)
title(sprintf('Comparison of the Objective Forward CIR Length Algorithms for %s: Definition vs Approximation', selected_forward_relationship_title))
xlabel('t')
ylabel('Objective Forward CIR Length')
legend('Efficient Lower-Bound Approximation', 'Definition', NumColumns=2)
box on
grid on
fontsize(16, 'points')

end

% Heatmap of the normalised forward CIR metric for the selected topographic 
% model conditional causal relationship:
%     δ^f(T';t)/max{δ^f(T';t): T'∈[t,T]},
% over natural time t and lagged observational time after t, T'-t. This is the
% CIR metric from Section 2.3.1 of the paper with t fixed and T' varying:
%     δ^f(T';t) = δ(t,T')
% normalised by its maximum over T'∈[t,T].
if calculate_and_plot_normalised_forward_CIR_metric

figure('WindowState', 'maximized');

% The plotting on the y-axis is done in terms of the lagged observational time 
% after t, T'-t, and in the smaller current-natural-time-centred lagged 
% observational time window defined by lag_obs_time_end_plot for optimal 
% plotting.
forw_metric_max = max_forw_RE_metric(plot_idx);
% We apply the same RE_metric_threshold mask convention before normalising the 
% optional CIR metric heatmap values, as it was used for calculating the 
% objective CIRs while avoiding operationally inflated values.
forw_metric_max(~forw_RE_metric_mask(plot_idx)) = NaN;
forw_data = forw_RE_metric;
clear forw_RE_metric
forw_data = forw_data./forw_metric_max;
% To avoid script errors during this optional heatmap plotting, we set the 
% non-finite normalised CIR metric values to NaN and, since we plot on a 
% logarithmic scale, we take the log10 of the absolute value and real part of 
% the normalised CIR metric values. Nevertheless, for transparency and as a 
% diagnostic summary, a brief report of the display-only numerical adjustments 
% made to the normalised CIR metric values for the optional logarithmic heatmap 
% plotting, i.e. number of non-real, non-finite, and non-positive values, etc., 
% is printed to the console for the user's information. The computed CIR metrics 
% and lengths remain unchanged.
shared_helper('report_heatmap_display_diagnostic', forw_data, plot_time, 'Forward')
forw_data = log10(abs(real(forw_data)));
forw_data(~isfinite(forw_data)) = NaN;
h = imagesc([time_start_plot time_end_plot], [0, (forw_lag_steps-1)*dt], forw_data(1:forw_lag_steps,:));
set(h, 'AlphaData', ~isnan(forw_data(1:forw_lag_steps,:)))
colormap("jet")
clim([-10, 0])
cb = colorbar('eastoutside', Ticks=-10:0, TickLabels=arrayfun(@(x) sprintf('10^{%.1f}', x), -10:0, 'UniformOutput', false));
cb.Position(1) = cb.Position(1) + 0.1;
cb.Position(3) = 0.015;
set(gca, 'Color', [0.7, 0.7, 0.7])
set(gca, 'YDir','reverse')
ylim([0, (forw_lag_steps-1)*dt])
title({['Normalised Forward CIR Metric for ', selected_forward_relationship_title, ':'], ...
       '\delta^f(T'';t)/max_{T''\in[t,T]}\{\delta^f(T'';t)\}, \delta^f(T'';t):=\delta(t,T'') (Logarithmic Scale)'}, ...
      'Interpreter', 'tex')
xlabel('t (Natural Time)')
ylabel("T'-t (Lagged Observational Time After t)")
fontsize(16, 'points')

end

% Time series of the ACI metric, heatmap of the subjective backward CIR length
% over time and ε, and time series of the computationally efficient approximate 
% objective backward CIR length for the selected topographic model conditional 
% causal relationship.
figure('WindowState', 'maximized');

subplot(3, 1, 1)
plot(plot_time, ACI_metric, 'k', LineWidth=1.5)
title(sprintf('ACI Metric for %s', selected_forward_relationship_title))
xlabel('t')
ylabel('Relative Entropy')
box on
grid on
fontsize(16, 'points')

subplot(3, 1, 2)
xx = plot_time;
yy = eps_ord_values;
[X, Y] = meshgrid(xx, yy);
pcolor(X, Y, log10(back_subjective_CIR(:, plot_idx)));
shading interp
colormap("jet")
clim([-2.5, 1.5])
cb = colorbar('eastoutside', Ticks=-2.5:0.5:1.5, TickLabels=arrayfun(@(x) sprintf('10^{%.1f}', x), -2.5:0.5:1.5, 'UniformOutput', false));
cb.Position(1) = cb.Position(1) + 0.1;
cb.Position(3) = 0.015;
ylim([lowest_order, highest_order])
set(gca, 'YDir','reverse')
title(sprintf('Subjective Backward CIR Length for %s (Logarithmic Scale)', selected_backward_relationship_title))
xlabel('T (Observational Time)')
ylabel('ε (Relative Entropy Threshold)')
yticks(epsilon_axis_tick_values)
yticklabels(arrayfun(@(x) sprintf('10^{%g}', x), epsilon_axis_tick_values, 'UniformOutput', false))
fontsize(16, 'points')

subplot(3, 1, 3)
plot(plot_time, back_approx_objective_CIR(plot_idx), 'Color', [0 0.247 0.541], LineWidth=1.5)
xlim([time_start_plot, time_end_plot])
title(sprintf('Approximate Objective Backward CIR Length for %s', selected_backward_relationship_title))
xlabel('T')
ylabel('Backward CIR Length')
set(gca,'XGrid', 'on', 'YGrid', 'off')
box on
grid on
fontsize(16, 'points')

% Comparison of the time series of the exact objective backward CIR, calculated
% via the ε-average definition of the subjective backward CIR, and its
% computationally efficient upper-bounding approximation.
if calculate_and_plot_exact_objective_backward_CIR

figure('WindowState', 'maximized');
plot(plot_time, back_approx_objective_CIR(plot_idx), 'Color', [0 0.247 0.541], LineWidth=1.5)
hold on
plot(plot_time, back_defn_objective_CIR(plot_idx), 'k--', LineWidth=1)
title(sprintf('Comparison of the Objective Backward CIR Length Algorithms for %s: Definition vs Approximation', selected_backward_relationship_title))
xlabel('T')
ylabel('Objective Backward CIR Length')
legend('Efficient Upper-Bound Approximation', 'Definition', NumColumns=2)
box on
grid on
fontsize(16, 'points')

end

% Heatmap of the normalised complete backward CIR metric for the selected 
% topographic model conditional causal relationship:
%     lim_{T'→T^-} δ^b(t;T')/max_t{lim_{T'→T^-} δ^b(t;T')},
% over the current online-smoother observation time T and backward lag T-t. Here
% T denotes the moving observation time t_N, not the terminal simulation time.
% This is the centred complete backward form of the CIR metric from Section 
% 2.3.1:
%     lim_{T'→T^-} δ^b(t;T') := lim_{T'→T^-} |δ(t,T') - δ(0,T')|,
% normalised by its maximum over the retained natural-time window. Note that 
% this t-maximum in the normalised complete backward CIR metric is taken over 
% the retained natural-time window (shortened by lag_bound), while still 
% considering the ACI and CIR analysis window of [analysis_time_start,
% analysis_time_end], i.e.
%     t ∈ [T-lag_bound,T] 
%         = [min{analysis_time_start, analysis_time_end-lag_bound},analysis_time_end]
%         = [{earliest retained t closer to t=0},analysis_time_end] ⊆ [analysis_time_start,analysis_time_end].
if calculate_and_plot_normalised_backward_CIR_metric

figure('WindowState', 'maximized');

% The plotting on the y-axis is done in terms of the backward lag, T-t, and in 
% the smaller natural-time-centred, current-observational-time-based backward
% lag window defined by back_lag_time_end_plot for optimal plotting.
back_metric_max = back_max_RE_metric(plot_idx);
% We apply the same RE_metric_threshold mask convention before normalising the 
% optional CIR metric heatmap values, as it was used for calculating the 
% objective CIRs while avoiding operationally inflated values.
back_metric_max(~back_RE_metric_mask(plot_idx)) = NaN;
back_data = back_complete_RE_metric;
clear back_complete_RE_metric
back_data = back_data./back_metric_max;
% To avoid script errors during this optional heatmap plotting, we set the 
% non-finite normalised CIR metric values to NaN and, since we plot on a 
% logarithmic scale, we take the log10 of the absolute value and real part of 
% the normalised CIR metric values. Nevertheless, for transparency and as a 
% diagnostic summary, a brief report of the display-only numerical adjustments 
% made to the normalised CIR metric values for the optional logarithmic heatmap 
% plotting, i.e. number of non-real, non-finite, and non-positive values, etc., 
% is printed to the console for the user's information. The computed CIR metrics 
% and lengths remain unchanged.
shared_helper('report_heatmap_display_diagnostic', back_data, plot_time, 'Complete Backward')
back_data = log10(abs(real(back_data)));
back_data(~isfinite(back_data)) = NaN;
h = imagesc([time_start_plot time_end_plot], [0, (back_lag_steps-1)*dt], back_data(1:back_lag_steps,:));
set(h, 'AlphaData', ~isnan(back_data(1:back_lag_steps,:)))
colormap("jet")
clim([-10, 0])
cb = colorbar('eastoutside', Ticks=-10:0, TickLabels=arrayfun(@(x) sprintf('10^{%.1f}', x), -10:0, 'UniformOutput', false));
cb.Position(1) = cb.Position(1) + 0.1;
cb.Position(3) = 0.015;
set(gca, 'Color', [0.7, 0.7, 0.7])
set(gca, 'YDir','reverse')
xlim([time_start_plot, time_end_plot])
ylim([0, (back_lag_steps-1)*dt])
title({['Normalised Complete Backward CIR Metric for ', selected_backward_relationship_title, ':'], ...
       'lim_{T''\rightarrow T^-}\delta^b(t;T'')/max_{t\in[0,T]}\{lim_{T''\rightarrow T^-}\delta^b(t;T'')\},', ...
       'lim_{T''\rightarrow T^-}\delta^b(t;T''):=lim_{T''\rightarrow T^-}|\delta(t,T'')-\delta(0,T'')| (Logarithmic Scale)'}, ...
      'Interpreter', 'tex')
xlabel('T (Observational Time)')
ylabel('T-t (Backward Lag Before T)')
fontsize(16, 'points')

end
% RENDER_3D_DIGITAL_TWIN
% Publication-grade 3D Glass-Mesh Digital Twin Dashboards (MATLAB R2025a headless).
% Uses ONLY real anatomical triangle meshes / native 0.7 mm MRI isosurfaces and
% REAL solved 100 kHz complex 3D FVM-CEM potential fields from data/dual_sensors_viz.mat
% (zero synthetic sin/cos, zero hardcoded PE).
%
% Generates 6 high-resolution PNG dashboards in eidors_pipeline/demo_outputs/:
%   1. twin_3d_cranial_ring.png    (SAH262.mat + G2a ring 16-el)
%   2. twin_3d_thorax_ring.png     (BodyParts3D Torso/Lungs/Heart/Trachea + G2a ring)
%   3. twin_3d_breast_planar.png   (PHENOMENO native 0.7mm MRI + IDC tumor + 4x4 patch)
%   4. twin_3d_calf_dual.png       (BodyParts3D Calf: Ring G2a vs Planar 4x4)
%   5. twin_3d_thigh_dual.png      (BodyParts3D Thigh: Ring G2a vs Planar 4x4)
%   6. twin_3d_forearm_dual.png    (BodyParts3D Forearm: Ring G2a vs Planar 4x4)

function render_3d_digital_twin()
    clc; close all;
    repo_root = 'D:\Lomba\EIT-Project';
    pipe_dir  = fullfile(repo_root, 'eidors_pipeline');
    raw_dir   = fullfile(pipe_dir, 'raw_external');
    out_dir   = fullfile(pipe_dir, 'demo_outputs');
    viz_path  = fullfile(pipe_dir, 'data', 'dual_sensors_viz.mat');
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end

    fprintf('[1/6] Loading real solved 3D CEM potentials: %s\n', viz_path);
    V = load(viz_path);

    % ---- 1. CRANIAL (SAH262.mat, Ring G2a) ----
    fprintf('[2/6] Rendering Cranial 3D Glass-Mesh (SAH262 + G2a)...\n');
    S = load('C:\Users\LENOVO\Documents\MATLAB\SAH262.mat', 'vtx', 'tri', 'materials');
    vtx = double(S.vtx); tri = double(S.tri); ref = double(S.materials.ref(:));
    F_brain = extract_outer_faces(tri(ref == 2, :));
    F_scalp = extract_outer_faces(tri); % true smooth outer skin surface only (no inner-scalp speckles)
    % Decimate slightly? No! SAH262 outer faces are already ~12-20k tris -> super fast & sharp!
    render_single_sensor_dashboard( ...
        V.cranial_ring, vtx, F_scalp, vtx, F_brain, ...
        'Cranial — UCLH SAH262.mat (Ring G2a, 16-el, 100 kHz)', ...
        fullfile(out_dir, 'twin_3d_cranial_ring.png'), [-38, 18], ...
        {[0.25 0.55 0.90]}, 'Brain Parenchyma (Real SAH262)', []);

    % ---- 2. THORAX (Zenodo 11047831 STLs, Ring G2a) ----
    fprintf('[3/6] Rendering Thorax 3D Glass-Mesh (Torso/Lungs/Heart/Trachea + G2a)...\n');
    tdir = fullfile(raw_dir, 'torso_11047831_stl', 'stl');
    tr_skin  = stlread_safe(fullfile(tdir, 'Skin torso.stl'));
    tr_ll    = stlread_safe(fullfile(tdir, 'Lung left.stl'));
    tr_lr    = stlread_safe(fullfile(tdir, 'Lung right.stl'));
    tr_heart = stlread_safe(fullfile(tdir, 'Heart shell.stl'));
    tr_trach = stlread_safe(fullfile(tdir, 'Trachea.stl'));
    render_thorax_dashboard( ...
        V.thorax_ring, tr_skin, tr_ll, tr_lr, tr_heart, tr_trach, ...
        fullfile(out_dir, 'twin_3d_thorax_ring.png'));

    % ---- 3. BREAST (PHENOMENO native 0.7mm MRI isosurface, Planar 4x4) ----
    fprintf('[4/6] Rendering Breast 3D Glass-Mesh (PHENOMENO MRI + Real Tumor + Planar 4x4)...\n');
    B = load(fullfile(raw_dir, 'breast_5887359', 'PHENOMENO_Breast_phantom_model_2021-09-12_V1', 'Breast3DMatrix.mat'));
    render_breast_dashboard(V.breast_planar, B.box_breast, fullfile(out_dir, 'twin_3d_breast_planar.png'));

    % ---- 4. CALF (BodyParts3D, Dual: Ring G2a vs Planar 4x4) ----
    fprintf('[5/6] Rendering Extremity Calf, Thigh & Forearm Dual-Sensor Dashboards...\n');
    bp = fullfile(raw_dir, 'bp3d_extremity');
    calf_skin = crop_stl_z(stlread_safe(fullfile(bp, 'right_leg_skin_remesh25k.stl')), 185, 355);
    calf_bones = { ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_tibia_FMA24477.stl')), 185, 355), ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_fibula_FMA24480.stl')), 185, 355)};
    calf_musc = { ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_gastroc_medial_FMA45957.stl')), 185, 355), ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_gastroc_lateral_FMA45960.stl')), 185, 355), ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_soleus_FMA22558.stl')), 185, 355), ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_tibialis_ant_FMA22544.stl')), 185, 355)};
    render_dual_limb_dashboard(V.calf_ring, V.calf_planar, calf_skin, calf_bones, calf_musc, ...
        'Extremity: Calf / Betis (BodyParts3D) — Ring G2a vs Planar 4x4 Patch', ...
        fullfile(out_dir, 'twin_3d_calf_dual.png'), [-35, 22]);

    % ---- 5. THIGH (BodyParts3D, Dual: Ring G2a vs Planar 4x4) ----
    thigh_skin  = crop_stl_z(stlread_safe(fullfile(bp, 'right_leg_skin_remesh25k.stl')), 505, 715);
    thigh_bones = {crop_stl_z(stlread_safe(fullfile(bp, 'right_femur_FMA24474.stl')), 505, 715)};
    render_dual_limb_dashboard(V.thigh_ring, V.thigh_planar, thigh_skin, thigh_bones, {}, ...
        'Extremity: Thigh / Paha (BodyParts3D) — Ring G2a vs Planar 4x4 Patch', ...
        fullfile(out_dir, 'twin_3d_thigh_dual.png'), [-35, 22]);

    % ---- 6. FOREARM (BodyParts3D cropped right arm, Dual: Ring G2a vs Planar 4x4) ----
    fskin = stlread_safe(fullfile(bp, 'full_body_skin_FMA7163.stl'));
    fa_skin = crop_stl_xz(fskin, -300, -175, 845, 1035);
    fa_bones = { ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_radius_FMA23464.stl')), 845, 1035), ...
        crop_stl_z(stlread_safe(fullfile(bp, 'right_ulna_FMA23467.stl')), 845, 1035)};
    fa_musc = {crop_stl_z(stlread_safe(fullfile(bp, 'right_brachioradialis_FMA38486.stl')), 845, 1035)};
    render_dual_limb_dashboard(V.forearm_ring, V.forearm_planar, fa_skin, fa_bones, fa_musc, ...
        'Extremity: Forearm / Lengan Bawah (BodyParts3D) — Ring G2a vs Planar 4x4 Patch', ...
        fullfile(out_dir, 'twin_3d_forearm_dual.png'), [-35, 22]);

    fprintf('[6/6] ALL_3D_GLASS_MESH_RENDERS_COMPLETE\n');
end

% =========================================================================
%  HELPERS
% =========================================================================

function F_out = extract_outer_faces(tets)
    % Return boundary triangular faces appearing exactly once among tetrahedra.
    all_f = [tets(:,[1 2 3]); tets(:,[1 2 4]); tets(:,[1 3 4]); tets(:,[2 3 4])];
    sorted_f = sort(all_f, 2);
    [~, ia, ic] = unique(sorted_f, 'rows');
    cnt = accumarray(ic, 1);
    F_out = all_f(ia(cnt == 1), :);
end

function tr = stlread_safe(path)
    t = stlread(path);
    tr.P = double(t.Points);
    tr.C = double(t.ConnectivityList);
end

function tr = crop_stl_z(tr_in, zlo, zhi)
    cz = (tr_in.P(tr_in.C(:,1),3) + tr_in.P(tr_in.C(:,2),3) + tr_in.P(tr_in.C(:,3),3)) / 3;
    keep = (cz >= zlo) & (cz <= zhi);
    tr = compact_tr(tr_in.P, tr_in.C(keep, :));
end

function tr = crop_stl_xz(tr_in, xlo, xhi, zlo, zhi)
    cx = (tr_in.P(tr_in.C(:,1),1) + tr_in.P(tr_in.C(:,2),1) + tr_in.P(tr_in.C(:,3),1)) / 3;
    cz = (tr_in.P(tr_in.C(:,1),3) + tr_in.P(tr_in.C(:,2),3) + tr_in.P(tr_in.C(:,3),3)) / 3;
    keep = (cx >= xlo) & (cx <= xhi) & (cz >= zlo) & (cz <= zhi);
    tr = compact_tr(tr_in.P, tr_in.C(keep, :));
end

function tr = compact_tr(P, C)
    [u, ~, ic] = unique(C(:));
    tr.P = P(u, :);
    tr.C = reshape(ic, size(C));
end

function vals = interp_phi_to_verts(verts, case_s)
    % Pure base-MATLAB BLAS-accelerated nearest-voxel lookup from REAL 3D CEM potentials.
    % (Zero toolbox dependency; handles 50k+ points in ~0.1s per mesh.)
    P = single(case_s.act_xyz_mm);
    V = single(verts);
    phi = double(case_s.phi_norm(:));
    p2 = sum(P.^2, 2).';
    nV = size(V, 1);
    vals = zeros(nV, 1);
    bs = 1024;
    for i0 = 1:bs:nV
        i1 = min(i0 + bs - 1, nV);
        Vb = V(i0:i1, :);
        D = sum(Vb.^2, 2) + p2 - 2 * (Vb * P.');
        [~, idx] = min(D, [], 2);
        vals(i0:i1) = phi(idx);
    end
end

function draw_electrodes(el_xyz, drive_pair, radius_mm)
    [sx, sy, sz] = sphere(14);
    dp = double(drive_pair) + 1; % 1-based MATLAB
    for k = 1:size(el_xyz, 1)
        if k == dp(1)
            col = [0.92 0.16 0.16]; % current source (+)
            r = radius_mm * 1.35;
        elseif k == dp(2)
            col = [0.10 0.35 0.95]; % current sink (-)
            r = radius_mm * 1.35;
        else
            col = [0.96 0.72 0.12]; % voltage pickup
            r = radius_mm;
        end
        surf(el_xyz(k,1)+r*sx, el_xyz(k,2)+r*sy, el_xyz(k,3)+r*sz, ...
             'FaceColor', col, 'EdgeColor', 'none', 'FaceAlpha', 0.95);
    end
end

function setup_glass_ax(vw)
    axis equal; grid on; box off;
    view(vw(1), vw(2));
    camlight('headlight');
    camlight('right');
    lighting gouraud;
    material dull;
    xlabel('X (mm)', 'FontWeight', 'bold', 'Color', 'k');
    ylabel('Y (mm)', 'FontWeight', 'bold', 'Color', 'k');
    zlabel('Z (mm)', 'FontWeight', 'bold', 'Color', 'k');
    set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'ZColor', 'k', ...
             'GridColor', [0.35 0.35 0.35], 'FontSize', 9, 'GridAlpha', 0.22);
end

function st = make_fig(w, h)
    st = figure('Visible', 'off', 'Units', 'pixels', 'Position', [0 0 w h], ...
                'Color', 'w', 'InvertHardcopy', 'off');
    try theme(st, 'light'); catch, end
end

function render_single_sensor_dashboard(case_s, v_outer, F_outer, v_inner, F_inner, title_str, out_png, vw, ~, inner_lbl, ~)
    fig = make_fig(1800, 680);
    phi_v = interp_phi_to_verts(v_outer, case_s);

    % Panel A: Real solved 3D CEM Potential Field on skin + 16 physical electrodes
    subplot(1, 3, 1); hold on;
    trisurf(F_outer, v_outer(:,1), v_outer(:,2), v_outer(:,3), phi_v, ...
            'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceAlpha', 0.94);
    draw_electrodes(double(case_s.el_xyz_mm), case_s.drive_pair, 4.2);
    colormap(gca, 'parula'); caxis([-1 1]);
    cb = colorbar('southoutside'); cb.Color = 'k'; cb.Label.Color = 'k'; cb.Label.String = 'Real Solved Electric Potential \Phi (norm., 100 kHz)';
    setup_glass_ax(vw);
    title(sprintf('[A] Real 3D CEM Potential Field\nreciprocity = %.2e | n_{act} = %d', case_s.recip_err, case_s.n_act), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    % Panel B: Translucent Glass Anatomy + Inner Compartment
    subplot(1, 3, 2); hold on;
    trisurf(F_outer, v_outer(:,1), v_outer(:,2), v_outer(:,3), ...
            'FaceColor', [0.70 0.74 0.79], 'EdgeColor', 'none', 'FaceAlpha', 0.12);
    trisurf(F_inner, v_inner(:,1), v_inner(:,2), v_inner(:,3), ...
            'FaceColor', [0.28 0.56 0.88], 'EdgeColor', 'none', 'FaceAlpha', 0.50);
    draw_electrodes(double(case_s.el_xyz_mm), case_s.drive_pair, 3.8);
    setup_glass_ax(vw);
    title(sprintf('[B] Glass-Mesh Anatomy + 16-el %s\n%s', strrep(char(case_s.sensor_type),'_',' '), inner_lbl), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    % Panel C: Cross-plane view (top-down XY) showing electrode belt alignment
    subplot(1, 3, 3); hold on;
    trisurf(F_outer, v_outer(:,1), v_outer(:,2), v_outer(:,3), ...
            'FaceColor', [0.78 0.81 0.85], 'EdgeColor', 'none', 'FaceAlpha', 0.18);
    trisurf(F_inner, v_inner(:,1), v_inner(:,2), v_inner(:,3), ...
            'FaceColor', [0.85 0.25 0.25], 'EdgeColor', 'none', 'FaceAlpha', 0.32);
    el = double(case_s.el_xyz_mm);
    plot3([el(1:2:end,1); el(1,1)], [el(1:2:end,2); el(1,2)], [el(1:2:end,3); el(1,3)], '-', 'Color', [0.15 0.45 0.85], 'LineWidth', 1.8);
    plot3([el(2:2:end,1); el(2,1)], [el(2:2:end,2); el(2,2)], [el(2:2:end,3); el(2,3)], '-', 'Color', [0.90 0.45 0.10], 'LineWidth', 1.8);
    draw_electrodes(el, case_s.drive_pair, 4.0);
    setup_glass_ax([0, 90]);
    title(sprintf('[C] Top-Down 2-Ring G2a Belt Seating\n(Red=I+, Blue=I-, Yellow=V pickup)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    sgtitle(title_str, 'FontWeight', 'bold', 'FontSize', 14, 'Color', 'k');
    print(fig, out_png, '-dpng', '-r190');
    close(fig);
    fprintf('   saved %s\n', out_png);
end

function render_thorax_dashboard(case_s, tr_skin, tr_ll, tr_lr, tr_heart, tr_trach, out_png)
    fig = make_fig(1850, 700);
    skin_c = crop_stl_z(tr_skin, 1060, 1420);
    phi_v = interp_phi_to_verts(skin_c.P, case_s);

    subplot(1, 3, 1); hold on;
    trisurf(skin_c.C, skin_c.P(:,1), skin_c.P(:,2), skin_c.P(:,3), phi_v, ...
            'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceAlpha', 0.90);
    draw_electrodes(double(case_s.el_xyz_mm), case_s.drive_pair, 7.5);
    colormap(gca, 'parula'); caxis([-1 1]);
    cb = colorbar('southoutside'); cb.Color = 'k'; cb.Label.Color = 'k'; cb.Label.String = 'Real Solved Electric Potential \Phi (norm., 100 kHz)';
    setup_glass_ax([-28, 16]);
    title(sprintf('[A] Real 3D CEM Potential Field\nreciprocity = %.2e | n_{act} = %d', case_s.recip_err, case_s.n_act), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    subplot(1, 3, 2); hold on;
    trisurf(skin_c.C, skin_c.P(:,1), skin_c.P(:,2), skin_c.P(:,3), ...
            'FaceColor', [0.75 0.78 0.82], 'EdgeColor', 'none', 'FaceAlpha', 0.11);
    trisurf(tr_ll.C, tr_ll.P(:,1), tr_ll.P(:,2), tr_ll.P(:,3), ...
            'FaceColor', [0.35 0.65 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.42);
    trisurf(tr_lr.C, tr_lr.P(:,1), tr_lr.P(:,2), tr_lr.P(:,3), ...
            'FaceColor', [0.35 0.65 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.42);
    trisurf(tr_heart.C, tr_heart.P(:,1), tr_heart.P(:,2), tr_heart.P(:,3), ...
            'FaceColor', [0.85 0.16 0.18], 'EdgeColor', 'none', 'FaceAlpha', 0.85);
    trisurf(tr_trach.C, tr_trach.P(:,1), tr_trach.P(:,2), tr_trach.P(:,3), ...
            'FaceColor', [0.90 0.88 0.78], 'EdgeColor', 'none', 'FaceAlpha', 0.75);
    draw_electrodes(double(case_s.el_xyz_mm), case_s.drive_pair, 7.0);
    setup_glass_ax([-28, 16]);
    title(sprintf('[B] Glass-Mesh Thorax: Lungs, Heart & Trachea\n(Zenodo 11047831 / BodyParts3D)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    subplot(1, 3, 3); hold on;
    trisurf(skin_c.C, skin_c.P(:,1), skin_c.P(:,2), skin_c.P(:,3), ...
            'FaceColor', [0.75 0.78 0.82], 'EdgeColor', 'none', 'FaceAlpha', 0.11);
    trisurf(tr_ll.C, tr_ll.P(:,1), tr_ll.P(:,2), tr_ll.P(:,3), ...
            'FaceColor', [0.35 0.65 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.35);
    trisurf(tr_lr.C, tr_lr.P(:,1), tr_lr.P(:,2), tr_lr.P(:,3), ...
            'FaceColor', [0.35 0.65 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.35);
    trisurf(tr_heart.C, tr_heart.P(:,1), tr_heart.P(:,2), tr_heart.P(:,3), ...
            'FaceColor', [0.85 0.16 0.18], 'EdgeColor', 'none', 'FaceAlpha', 0.75);
    el = double(case_s.el_xyz_mm);
    plot3([el(1:2:end,1); el(1,1)], [el(1:2:end,2); el(1,2)], [el(1:2:end,3); el(1,3)], '-', 'Color', [0.15 0.45 0.85], 'LineWidth', 2.0);
    plot3([el(2:2:end,1); el(2,1)], [el(2:2:end,2); el(2,2)], [el(2:2:end,3); el(2,3)], '-', 'Color', [0.90 0.45 0.10], 'LineWidth', 2.0);
    draw_electrodes(el, case_s.drive_pair, 7.0);
    setup_glass_ax([0, 90]);
    title(sprintf('[C] Top-Down 2-Ring G2a Belt Seating\n(Red=I+, Blue=I-, Yellow=V pickup)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    sgtitle('Thorax — Real BodyParts3D Torso Organ Meshes (Ring G2a, 16-el, 100 kHz)', 'FontWeight', 'bold', 'FontSize', 14, 'Color', 'k');
    print(fig, out_png, '-dpng', '-r190');
    close(fig);
    fprintf('   saved %s\n', out_png);
end

function render_breast_dashboard(case_s, box_raw, out_png)
    % Downsample 2x ONLY for fast isosurface while preserving crisp anatomy & real IDC tumor
    b = double(box_raw(1:2:end, 1:2:end, 1:2:end));
    sz = size(b);
    xs = ((1:sz(1)) - 1 - sz(1)/2) * 1.4;
    ys = ((1:sz(2)) - 1 - sz(2)/2) * 1.4;
    zs = ((1:sz(3)) - 1 - sz(3)/2) * 1.6;
    [YY, XX, ZZ] = meshgrid(ys, xs, zs); % matches array (ix, iy, iz)

    m_skin  = smooth3(double(b ~= 0), 'box', 3);
    m_gland = smooth3(double(b == 42), 'box', 3);
    m_tum   = smooth3(double(b == 64), 'box', 3);

    fs = isosurface(XX, YY, ZZ, m_skin, 0.5);
    fg = isosurface(XX, YY, ZZ, m_gland, 0.4);
    ft = isosurface(XX, YY, ZZ, m_tum, 0.35);

    phi_v = interp_phi_to_verts(fs.vertices, case_s);
    el = double(case_s.el_xyz_mm);

    fig = make_fig(1850, 680);

    subplot(1, 3, 1); hold on;
    patch('Vertices', fs.vertices, 'Faces', fs.faces, 'FaceVertexCData', phi_v, ...
          'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceAlpha', 0.90);
    draw_electrodes(el, case_s.drive_pair, 4.0);
    colormap(gca, 'parula'); caxis([-1 1]);
    cb = colorbar('southoutside'); cb.Color = 'k'; cb.Label.Color = 'k'; cb.Label.String = 'Real Solved Electric Potential \Phi (norm., 100 kHz)';
    setup_glass_ax([-32, 30]);
    title(sprintf('[A] Planar 4x4 Patch on Real Breast MRI\nreciprocity = %.2e | n_{act} = %d', case_s.recip_err, case_s.n_act), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    subplot(1, 3, 2); hold on;
    patch('Vertices', fs.vertices, 'Faces', fs.faces, 'FaceColor', [0.85 0.78 0.72], 'EdgeColor', 'none', 'FaceAlpha', 0.14);
    if ~isempty(fg.vertices)
        patch('Vertices', fg.vertices, 'Faces', fg.faces, 'FaceColor', [0.65 0.42 0.85], 'EdgeColor', 'none', 'FaceAlpha', 0.32);
    end
    if ~isempty(ft.vertices)
        patch('Vertices', ft.vertices, 'Faces', ft.faces, 'FaceColor', [0.90 0.10 0.12], 'EdgeColor', 'none', 'FaceAlpha', 0.95);
    end
    draw_electrodes(el, case_s.drive_pair, 3.8);
    setup_glass_ax([-32, 30]);
    title(sprintf('[B] Glass-Mesh Breast + Glandular + REAL IDC Tumor\n(Zenodo 5887359 / PHENOMENO, label=64)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    subplot(1, 3, 3); hold on;
    patch('Vertices', fs.vertices, 'Faces', fs.faces, 'FaceColor', [0.85 0.78 0.72], 'EdgeColor', 'none', 'FaceAlpha', 0.14);
    if ~isempty(ft.vertices)
        patch('Vertices', ft.vertices, 'Faces', ft.faces, 'FaceColor', [0.90 0.10 0.12], 'EdgeColor', 'none', 'FaceAlpha', 0.95);
    end
    % Draw 4x4 planar grid lines
    for r = 0:3
        idx = r*4 + (1:4);
        plot3(el(idx,1), el(idx,2), el(idx,3), '-', 'Color', [0.20 0.45 0.85], 'LineWidth', 1.6);
    end
    for c = 1:4
        idx = c:4:16;
        plot3(el(idx,1), el(idx,2), el(idx,3), '-', 'Color', [0.20 0.45 0.85], 'LineWidth', 1.6);
    end
    draw_electrodes(el, case_s.drive_pair, 3.8);
    setup_glass_ax([0, 88]);
    title(sprintf('[C] Top-Down Planar 4x4 Patch vs Real Tumor\n(Red=I+ diag, Blue=I- diag, Yellow=V pickup)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    sgtitle('Breast — Real PHENOMENO Patient MRI (Planar 4x4 Patch, 16-el, 100 kHz)', 'FontWeight', 'bold', 'FontSize', 14, 'Color', 'k');
    print(fig, out_png, '-dpng', '-r190');
    close(fig);
    fprintf('   saved %s\n', out_png);
end

function render_dual_limb_dashboard(case_ring, case_plan, tr_skin, bones, muscs, title_str, out_png, vw)
    fig = make_fig(1850, 680);

    % Panel A: Ring G2a Real Potential
    subplot(1, 3, 1); hold on;
    phi_r = interp_phi_to_verts(tr_skin.P, case_ring);
    trisurf(tr_skin.C, tr_skin.P(:,1), tr_skin.P(:,2), tr_skin.P(:,3), phi_r, ...
            'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceAlpha', 0.90);
    draw_electrodes(double(case_ring.el_xyz_mm), case_ring.drive_pair, 3.2);
    colormap(gca, 'parula'); caxis([-1 1]);
    cb = colorbar('southoutside'); cb.Color = 'k'; cb.Label.Color = 'k'; cb.Label.String = 'Real \Phi (Ring G2a, 100 kHz)';
    setup_glass_ax(vw);
    title(sprintf('[A] Sabuk Sirkular G2a (16-el)\nreciprocity = %.2e', case_ring.recip_err), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    % Panel B: Glass-Mesh Real Anatomy (skin + bones + muscles)
    subplot(1, 3, 2); hold on;
    trisurf(tr_skin.C, tr_skin.P(:,1), tr_skin.P(:,2), tr_skin.P(:,3), ...
            'FaceColor', [0.76 0.78 0.82], 'EdgeColor', 'none', 'FaceAlpha', 0.14);
    for i = 1:numel(muscs)
        if isempty(muscs{i}.C), continue; end
        trisurf(muscs{i}.C, muscs{i}.P(:,1), muscs{i}.P(:,2), muscs{i}.P(:,3), ...
                'FaceColor', [0.78 0.20 0.26], 'EdgeColor', 'none', 'FaceAlpha', 0.42);
    end
    for i = 1:numel(bones)
        if isempty(bones{i}.C), continue; end
        trisurf(bones{i}.C, bones{i}.P(:,1), bones{i}.P(:,2), bones{i}.P(:,3), ...
                'FaceColor', [0.95 0.93 0.86], 'EdgeColor', 'none', 'FaceAlpha', 0.95);
    end
    setup_glass_ax(vw);
    title(sprintf('[B] Real Glass-Mesh Anatomy\n(Bones + Muscles inside Skin Shell)'), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    % Panel C: Planar 4x4 Patch Real Potential + 4x4 grid lines
    subplot(1, 3, 3); hold on;
    phi_p = interp_phi_to_verts(tr_skin.P, case_plan);
    trisurf(tr_skin.C, tr_skin.P(:,1), tr_skin.P(:,2), tr_skin.P(:,3), phi_p, ...
            'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceAlpha', 0.90);
    el = double(case_plan.el_xyz_mm);
    for r = 0:3
        idx = r*4 + (1:4);
        plot3(el(idx,1), el(idx,2), el(idx,3), '-', 'Color', [1 1 1], 'LineWidth', 1.6);
    end
    for c = 1:4
        idx = c:4:16;
        plot3(el(idx,1), el(idx,2), el(idx,3), '-', 'Color', [1 1 1], 'LineWidth', 1.6);
    end
    draw_electrodes(el, case_plan.drive_pair, 3.0);
    colormap(gca, 'parula'); caxis([-1 1]);
    cb2 = colorbar('southoutside'); cb2.Color = 'k'; cb2.Label.Color = 'k'; cb2.Label.String = 'Real \Phi (Planar 4x4, 100 kHz)';
    setup_glass_ax([168, 18]); % look directly at +Y side where planar 4x4 patch sits
    title(sprintf('[C] Patch Planar 4x4 (16-el)\nreciprocity = %.2e', case_plan.recip_err), 'FontWeight', 'bold', 'FontSize', 10.5, 'Color', 'k');

    sgtitle(title_str, 'FontWeight', 'bold', 'FontSize', 14, 'Color', 'k');
    print(fig, out_png, '-dpng', '-r190');
    close(fig);
    fprintf('   saved %s\n', out_png);
end

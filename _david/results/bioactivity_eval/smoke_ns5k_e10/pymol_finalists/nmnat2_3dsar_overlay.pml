# NMNAT2 Open-Source Qualitative 3D-SAR & Consensus Pharmacophore Overlay
bg_color white
set valence, 1
set stick_radius, 0.18
load nmnat2_templates.sdf, templates
split_states templates, prefix=tmpl_
delete templates
show sticks, tmpl_*
util.cbac tmpl_0001  # CUR_4g anchor

# 3D-SAR Volumetric Field Maps (Green=Hydrophobic, Blue=HBD Positive, Purple=Inactive Steric Clash)
load hydro_fav.cube, hydro_map
isosurface hydro_surf, hydro_map, 0.0500
color forest, hydro_surf
set transparency, 0.55, hydro_surf

load donor_fav.cube, donor_map
isosurface donor_surf, donor_map, 0.0500
color marine, donor_surf
set transparency, 0.55, donor_surf

load steric_excl.cube, excl_map
isosurface excl_surf, excl_map, 0.0500
color purple, excl_surf
set transparency, 0.65, excl_surf

# Consensus 3D Pharmacophore Spheres (fulopjoz AgglomerativeClustering)
pseudoatom pharm_1_donor, pos=[-2.031, -1.255, 0.259], label=Donor(100%)
show spheres, pharm_1_donor
set sphere_scale, 0.65, pharm_1_donor
set sphere_transparency, 0.45, pharm_1_donor
color marine, pharm_1_donor
pseudoatom pharm_2_aromatic, pos=[-4.165, -0.254, -0.345], label=Aromatic(67%)
show spheres, pharm_2_aromatic
set sphere_scale, 0.65, pharm_2_aromatic
set sphere_transparency, 0.45, pharm_2_aromatic
color orange, pharm_2_aromatic
pseudoatom pharm_3_aromatic, pos=[2.315, 0.309, 0.358], label=Aromatic(100%)
show spheres, pharm_3_aromatic
set sphere_scale, 0.65, pharm_3_aromatic
set sphere_transparency, 0.45, pharm_3_aromatic
color orange, pharm_3_aromatic
pseudoatom pharm_4_hydrophobe, pos=[1.110, 0.345, 0.105], label=Hydrophobe(100%)
show spheres, pharm_4_hydrophobe
set sphere_scale, 0.65, pharm_4_hydrophobe
set sphere_transparency, 0.45, pharm_4_hydrophobe
color forest, pharm_4_hydrophobe
pseudoatom pharm_5_hydrophobe, pos=[3.755, 0.116, 0.490], label=Hydrophobe(100%)
show spheres, pharm_5_hydrophobe
set sphere_scale, 0.65, pharm_5_hydrophobe
set sphere_transparency, 0.45, pharm_5_hydrophobe
color forest, pharm_5_hydrophobe

# Top DrugEx Finalists Aligned in NMNAT2 3D-SAR Frame
load top_drugex_leads.sdf, drugex_leads
show sticks, drugex_leads
util.cbam drugex_leads
zoom tmpl_0001, 4

# NMNAT2 Qualitative 3D-SAR Visual Overlay (NOT a quantitative ranking score)
bg_color white
set valence, 1
set stick_radius, 0.18
load nmnat2_templates.sdf, templates
split_states templates, prefix=tmpl_
delete templates
show sticks, tmpl_*
util.cbac tmpl_0001  # CUR_4g anchor

# Qualitative 3D-SAR Volumetric Field Maps (Green=Hydrophobic, Blue=HBD Positive, Purple=Inactive Steric Clash)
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

# Top DrugEx Finalists Aligned in NMNAT2 3D-SAR Frame
load top_drugex_leads.sdf, drugex_leads
show sticks, drugex_leads
util.cbam drugex_leads
zoom tmpl_0001, 4

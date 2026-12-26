//! The window's look, measured from the Design System page "38 · Kalango Train" (FigCraft): the KalangoOS tokens
//! (dark and light, `tokens-dark.css` / `tokens-light.css` of kalangoos/design), Inter and JetBrains Mono, no
//! shadows, radii 8 (window, panels) / 6 (cards) / 4 (controls, chips); circles only for dots, switches and the
//! window controls. Loaded at `STYLE_PROVIDER_PRIORITY_USER + 1` so a desktop theme in `~/.config/gtk-4.0` cannot
//! round the buttons or strip their padding (KalangoOS CSS traps).

/// Dark tokens (`tokens-dark.css`).
pub const DARK: &str = "
@define-color k_accent #A5A1E2; @define-color k_accent_fg #1C1D24; @define-color k_accent_text #A5A1E2;
@define-color k_base #121317; @define-color k_bg #16171B; @define-color k_blue #7CC3DF; @define-color k_border #26272F;
@define-color k_control #24252D; @define-color k_control2 #202027; @define-color k_coral #EFA2A6;
@define-color k_dim #7A7B88; @define-color k_divider #2E2F3A; @define-color k_field #1A1B21; @define-color k_gold #E5C98C;
@define-color k_knob #DCD3D3; @define-color k_muted #8E8F99; @define-color k_panel #101114; @define-color k_raised #2A2B35;
@define-color k_red #E06C75; @define-color k_sunken #18191E; @define-color k_surface #1C1D23; @define-color k_surface2 #22232B;
@define-color k_teal #8ED2C3; @define-color k_text #E2E2E6; @define-color k_text2 #B9BAC4;
@define-color k_select alpha(#A5A1E2, 0.18); @define-color k_knob_edge alpha(#000000, 0.08); @define-color k_slider_edge alpha(#000000, 0); @define-color k_veil alpha(#0B0C10, 0.62);
";

/// Light tokens (`tokens-light.css`).
pub const LIGHT: &str = "
@define-color k_accent #34CB79; @define-color k_accent_fg #FFFFFF; @define-color k_accent_text #248F55;
@define-color k_base #FFFFFF; @define-color k_bg #F0F0F5; @define-color k_blue #1E6690; @define-color k_border #E2E2EA;
@define-color k_control #E7E7EE; @define-color k_control2 #F0F0F5; @define-color k_coral #A93B44;
@define-color k_dim #A0A0B2; @define-color k_divider #D5D5E0; @define-color k_field #F0F0F5; @define-color k_gold #7A5611;
@define-color k_knob #FFFFFF; @define-color k_muted #6C6C80; @define-color k_panel #FFFFFF; @define-color k_raised #E7E7EE;
@define-color k_red #C0444D; @define-color k_sunken #FFFFFF; @define-color k_surface #FFFFFF; @define-color k_surface2 #F7F7FA;
@define-color k_teal #1A6E5D; @define-color k_text #322153; @define-color k_text2 #3D3D4D;
@define-color k_select alpha(#34CB79, 0.18); @define-color k_knob_edge #A8A8B4; @define-color k_slider_edge #A8A8B4; @define-color k_veil alpha(#0E0A14, 0.62);
";

/// The rules (the same for both themes; colours only through the tokens above).
pub const RULES: &str = r#"
window.train { background: @k_bg; color: @k_text; font-family: "Inter", "Inter Variable", sans-serif; font-size: 12px; box-shadow: none; border-radius: 8px; border: 1px solid @k_border; }
window.train.maximized, window.train.fullscreen, window.train.tiled { border-radius: 0; }
/* without a compositor GTK draws "solid" client-side decorations, with 4 px of padding inside the border: the content
   stays flush with the border, as in the design */
window.train.solid-csd { padding: 0; margin: 0; box-shadow: none; }
window.train * { outline-color: alpha(@k_accent, 0.6); }
label { color: inherit; }
/* an icon's drawing area is 1 px larger on each side than the icon's box (widgets.rs, icon_scaled) */
.icon-bleed { margin: -1px; }
.mono { font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; }
.muted { color: @k_muted; }
.dim { color: @k_dim; }
.text2 { color: @k_text2; }
.t10 { font-size: 10px; }
.t11 { font-size: 11px; }
.t12 { font-size: 12px; }
.t13 { font-size: 13px; }
.t15 { font-size: 15px; line-height: 18px; }
/* wrapped text keeps the design's line pitch (1,21 × the size, nearest whole pixel); GTK's own is taller (14 px at 11,
   17 px at 13). Low specificity and early: a component's own line-height, later in this sheet, wins. */
.wrap { line-height: 15px; }
.wrap.t10 { line-height: 12px; }
.wrap.t11 { line-height: 13px; }
.wrap.t12 { line-height: 15px; }
.wrap.t13 { line-height: 16px; }
/* the design's "Medium" texts */
.medium { font-weight: 500; }
.semibold { font-weight: 600; }
.title22 { font-size: 22px; font-weight: 600; }
.tnum { font-feature-settings: "tnum"; }

/* rail (64 px) */
.rail { background: @k_base; border-right: 1px solid @k_border; padding: 12px 10px 12px 9px; border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
window.train.maximized .rail, window.train.tiled .rail { border-radius: 0; }
.rail .divider { background: @k_border; min-height: 1px; min-width: 28px; }
button.nav { min-width: 44px; min-height: 40px; padding: 0; border-radius: 4px; background: transparent; border: none; box-shadow: none; color: @k_text; }
button.nav:hover { background: alpha(@k_text, 0.06); }
button.nav.selected { background: @k_select; }
.nav-marker { background: @k_accent; border-radius: 2px; min-width: 3px; min-height: 16px; }
.dot { background: @k_accent; border-radius: 99px; min-width: 6px; min-height: 6px; }

/* toolbar (48 px) */
window.train windowhandle, window.train headerbar { background: transparent; box-shadow: none; border: none; }
.toolbar { min-height: 48px; padding: 0 9px 0 12px; background: @k_bg; color: @k_text; }
.toolbar.narrow { padding: 0 9px 0 12px; }
.app-title { font-size: 13px; font-weight: 600; }
.searchbox { background: @k_field; border: 1px solid @k_border; border-radius: 4px; min-height: 30px; padding: 0 8px 0 10px; }
.searchbox entry, .searchbox text { background: transparent; border: none; box-shadow: none; outline: none; min-height: 0; padding: 0; color: @k_text; font-size: 12px; }
.searchbox entry > text > placeholder, .searchbox placeholder { color: @k_muted; opacity: 1; }
.kbd { background: @k_control; border-radius: 4px; padding: 1px 6px; color: @k_muted; font-size: 12px; font-weight: 600; }
button.toolbtn { min-width: 28px; min-height: 28px; padding: 0; border-radius: 4px; background: transparent; border: none; box-shadow: none; color: @k_text2; }
button.toolbtn:hover { background: @k_control; }
button.winctl { min-width: 16px; min-height: 16px; padding: 0; border-radius: 99px; background: @k_surface2; border: none; box-shadow: none; color: @k_text; }
button.winctl:hover { background: @k_raised; }
/* the design's minimize control: a 16 x 8 pill in the middle of the row, 8 px before the next; the menu 10 px before
   the controls and the search 10 px before the menu, as the design's toolbar spaces them */
button.winctl.min { min-width: 16px; min-height: 8px; margin-left: -2px; }
button.winctl.close:hover { background: @k_red; color: @k_accent_fg; }
menubutton.pagesel > button { min-height: 30px; padding: 0 8px 0 10px; border-radius: 4px; background: @k_surface2; border: none; box-shadow: none; color: @k_text; font-size: 12px; font-weight: 600; }
/* the minimize control's -2 px is for the wide toolbar: the narrow page selector keeps the design's 10 px before it */
menubutton.pagesel { margin-right: 2px; }
menubutton.toolbtn { margin-right: 3px; }
menubutton.toolbtn > button { min-width: 28px; min-height: 28px; padding: 0; border-radius: 4px; background: transparent; border: none; box-shadow: none; color: @k_text2; }
menubutton.toolbtn > button:hover, menubutton.pagesel > button:hover { background: @k_control; }
menubutton.btnflat > button { min-height: 36px; padding: 0 16px; border-radius: 4px; font-size: 13px; font-weight: 600; box-shadow: none; border: none; background: transparent; color: @k_text; }
menubutton.btnflat > button:hover { background: @k_control; }
button.pagesel { min-height: 30px; padding: 0 8px 0 10px; border-radius: 4px; background: @k_surface2; border: none; box-shadow: none; color: @k_text; font-size: 12px; font-weight: 600; }
button.pagesel:hover { background: @k_raised; }

/* content */
.content { padding: 0 10px 10px 10px; }
.panel { background: @k_surface; border-radius: 8px; }
.panel-header { min-height: 43px; padding: 0 12px 0 14px; border-bottom: 1px solid @k_border; }
/* the design rounds the half pixel of a 44 px header down the page, GTK up */
.panel-header.titled { min-height: 42px; padding-top: 1px; }
.panel-header.titled > .panel-title { padding-top: 2px; }
.panel-title { font-size: 13px; font-weight: 600; }
.panel-body { padding: 12px; }
.page { padding: 10px 12px; }
.page-header { padding: 3px 4px 8px 4px; }
.settings-page .page-header { padding-bottom: 9px; }

/* cards */
.card { background: @k_surface; border: 1px solid @k_border; border-radius: 6px; padding: 12px; }
.card.flush { padding: 0; }
.card.switches { padding-top: 11px; padding-bottom: 18px; }
.card.thresholds { padding-top: 11px; padding-bottom: 4px; }
.card.on { border-color: @k_accent; }
.card.error { border-color: @k_coral; }
.split-seg { border-radius: 3px; min-height: 10px; }
.split-seg.accent-bg { background: @k_accent; }
.split-seg.ok-bg { background: @k_teal; }
.split-seg.info-bg { background: @k_gold; }
.split-seg.muted-bg { background: @k_raised; }
.card-title { font-size: 12px; font-weight: 600; }
.title16 { font-size: 16px; font-weight: 600; }
.metric { padding-bottom: 9px; }
.metric .metric-label { font-size: 11px; color: @k_muted; }
.metric .metric-value { font-size: 22px; font-weight: 600; font-feature-settings: "tnum"; }
.metric .metric-note { font-size: 11px; color: @k_dim; }
.metric-value.warn { color: @k_gold; }
.metric-value.ok { color: @k_teal; }
.metric-value.error { color: @k_coral; }
.metric-value.accent { color: @k_accent_text; }

/* chips (19 px) */
.chip { min-height: 15px; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 500; background: @k_control; border: 1px solid @k_border; color: @k_text2; }
.chip.ok { background: @k_surface2; border-color: @k_teal; color: @k_teal; }
.chip.warn { background: @k_surface2; border-color: @k_gold; color: @k_gold; }
.chip.error { background: @k_surface2; border-color: @k_coral; color: @k_coral; }
.chip.info { background: @k_surface2; border-color: @k_blue; color: @k_blue; }
.chip.accent { background: @k_surface2; border-color: @k_accent; color: @k_accent_text; }
.chip.muted { color: @k_muted; }
button.chip { min-height: 15px; box-shadow: none; }
button.chip:hover { background: @k_raised; }
button.chip.active { background: @k_surface2; border-color: @k_teal; color: @k_teal; }

/* buttons (36 px) */
button.btn { min-height: 36px; padding: 0 16px; border-radius: 4px; font-size: 13px; font-weight: 600; box-shadow: none; border: none; background: transparent; color: @k_text; }
button.btn:hover { background: @k_control; }
button.btn.primary { background: @k_accent; color: @k_accent_fg; }
button.btn.primary:hover { background: shade(@k_accent, 1.06); }
button.btn.secondary { background: @k_surface2; }
button.btn.secondary:hover { background: @k_raised; }
button.btn.danger { background: @k_coral; color: @k_accent_fg; }
button.btn.small { min-height: 28px; padding: 0 12px; font-size: 12px; }
button.btn:disabled { background: @k_control2; color: @k_dim; }
button.btn.flat:disabled { background: transparent; }
button.btn.primary:disabled { background: @k_accent; color: @k_accent_fg; opacity: 0.5; }
window.train button.flat { color: @k_text; box-shadow: none; border: none; background-image: none; }
window.train button.flat:not(.btn) { background: transparent; }
window.train button.flat:not(.btn):hover { background: alpha(@k_raised, 0.5); }
button.litem { padding: 8px 12px; border-radius: 0; min-height: 0; }
button.todo { padding: 0; min-height: 15px; border-radius: 4px; }
button.trow-button { padding: 0; min-height: 0; border-radius: 0; }
button.round { min-width: 30px; min-height: 30px; padding: 0; border-radius: 99px; background: @k_surface2; border: none; box-shadow: none; color: @k_text2; }
button.round:hover { background: @k_raised; }
button.link { padding: 0; min-height: 0; background: transparent; border: none; box-shadow: none; color: @k_accent_text; font-size: 11px; }
button.link:hover { text-decoration: underline; }

/* segmented */
.segmented { background: @k_bg; border: 1px solid @k_border; border-radius: 4px; padding: 3px; }
.segmented button { min-height: 15px; padding: 6px 10px; border-radius: 4px; background: transparent; border: none; box-shadow: none; color: @k_muted; font-size: 12px; font-weight: 400; }
.segmented button:checked, .segmented button.on { background: @k_surface2; color: @k_text; font-weight: 600; }
.segmented button:disabled { color: @k_dim; }

/* filter row */
.filterbox { background: @k_field; border-radius: 4px; min-height: 26px; min-width: 180px; padding: 0 8px; }
entry.field { min-height: 34px; padding: 0 10px; background: @k_field; color: @k_text; border: 1px solid @k_border; border-radius: 4px; box-shadow: none; outline: none; }
entry.field:focus-within { border-color: @k_accent; }
.filterbox entry, .filterbox text { background: transparent; border: none; box-shadow: none; outline: none; min-height: 0; padding: 0; font-size: 11px; color: @k_text; }
.filterbox placeholder { color: @k_muted; opacity: 1; }

/* text fields of 40 px (forms, dialogs) */
entry.input { min-height: 36px; padding: 2px 12px 0; background: @k_field; color: @k_text; border: 1px solid @k_border; border-radius: 4px; box-shadow: none; outline: none; font-size: 13px; }
entry.input:focus-within { border-color: @k_accent; outline: none; }
entry.input.bad { border-color: @k_coral; }
entry.input > text > placeholder { color: @k_dim; opacity: 1; }
.editor { background: @k_field; border: 1px solid @k_border; border-radius: 4px; padding: 10px 12px; }
.editor textview, .editor textview > text { background: transparent; color: @k_text; font-size: 13px; }
.kv-value.mono, .codeblock .mono { line-height: 16px; }
.codeblock { background: @k_field; border-radius: 4px; padding: 10px 12px; }

/* dialogs, drawn inside the window (ui/dialog.rs) */
.dialog-veil { background: @k_veil; border-radius: 8px; }
window.train.maximized .dialog-veil, window.train.tiled .dialog-veil { border-radius: 0; }
.dialog { background: @k_surface; border: 1px solid @k_border; border-radius: 8px; color: @k_text; }
.dialog-title { padding: 16px 16px 0 16px; }
button.dialog-close { min-width: 19px; min-height: 19px; padding: 0; margin: -6px; background: transparent; border: none; box-shadow: none; border-radius: 4px; color: @k_muted; }
button.dialog-close:hover { background: @k_control; color: @k_text; }
.dialog-body { padding: 16px; }
.dialog-actions { padding: 12px 16px; background: @k_surface2; border-top: 1px solid @k_border; }
.card.facts { background: @k_surface2; }
.reading textview, .reading textview > text { background: transparent; color: @k_text; font-size: 12px; }
.reading button.list-row { padding: 0; min-height: 21px; }

/* the candidate's criteria and the promotion's steps: rows of a raised card, divided */
.criteria { background: @k_surface2; border-radius: 6px; }
.criterion { padding: 10px 12px; border-bottom: 1px solid @k_border; }
.criterion:last-child { border-bottom: none; }
/* a text button under a text: its words start where the text does */
button.flush { padding-left: 0; }

/* a run's log: its lines 20 px apart */
.run-log { font-size: 11px; line-height: 20px; color: @k_text2; }

/* table */
.thead { background: @k_sunken; min-height: 28px; padding: 0 12px; }
.thead label { font-size: 11px; font-weight: 500; color: @k_muted; }
.trow { min-height: 34px; padding: 0 12px; border-bottom: 1px solid @k_border; background: transparent; }
.trow.registry-row { min-height: 33px; }
.trow:hover { background: alpha(@k_raised, 0.5); }
button.cardbtn { color: @k_text; font-weight: 400; min-height: 0; box-shadow: none; }
button.cardbtn:hover, button.tile:hover { background: @k_raised; }
button.station { padding: 9px 10px; min-height: 34px; background: @k_surface; border: 1px solid @k_border; border-radius: 6px; box-shadow: none; color: @k_text; font-weight: 400; }
button.station:hover { background: @k_raised; }
button.station.ok { border-color: @k_teal; }
button.station.warn { border-color: @k_gold; }
button.station.accent { border: 2px solid @k_accent; padding: 8px 9px; }
button.station .station-value { color: @k_muted; }
button.station.ok .station-value { color: @k_teal; }
button.station.warn .station-value { color: @k_gold; }
button.station.accent .station-value { color: @k_accent_text; }
.lab-line { padding: 0 0 0 12px; }
.lab-rows { padding: 34px 8px 40px 0; }
.lab-column { padding-top: 8px; }
.lab-foot { padding: 8px 0 26px 0; }
button.cardbtn.bare { padding: 0; border: none; background: none; }
.trow.attention { background: @k_raised; }
.steps { padding: 8px 8px; }
button.round-action { min-width: 30px; min-height: 30px; padding: 0; border: none; border-radius: 99px; background: @k_control; box-shadow: none; color: @k_text; }
button.round-action:hover { background: @k_control2; }
.codeblock.yaml { padding: 10px; }
.codeblock.yaml label { line-height: 17px; }
button.step { min-height: 32px; padding: 0 10px; border: none; border-radius: 4px; background: transparent; box-shadow: none; font-weight: 400; color: @k_text2; }
button.step:hover { background: @k_control; }
button.step.selected { background: @k_select; color: @k_text; }
.step-dot { min-width: 18px; min-height: 18px; border-radius: 99px; background: @k_control; color: @k_muted; font-size: 10px; font-weight: 600; }
button.step.past .step-dot { background: @k_accent; color: @k_accent_fg; }
button.tile { color: @k_text; padding: 0 10px; background: @k_surface; border: 1px solid @k_border; border-radius: 6px; box-shadow: none; font-weight: 400; }
button.tile.on { background: @k_select; border-color: @k_accent; }
dropdown.tall > button { min-height: 38px; font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; }
entry.input.small { min-height: 22px; padding: 0 8px; }
checkbutton check { min-width: 14px; min-height: 14px; border-radius: 3px; background: @k_field; border: 1px solid @k_border; box-shadow: none; color: @k_accent_fg; -gtk-icon-size: 12px; }
checkbutton check:checked { background: @k_accent; border-color: @k_accent; }
entry.inline { min-height: 13px; padding: 0 4px; margin: -1px -4px; background: transparent; border: 1px solid transparent; border-radius: 4px; box-shadow: none; font-size: 12px; color: @k_text; }
entry.inline:hover { border-color: @k_border; }
entry.inline:focus-within { border-color: @k_accent; outline: none; background: @k_field; }
.trow.selected { background: @k_raised; }
.trow.tainted .tname { color: @k_text; }
list.plain, list.plain row { background: transparent; padding: 0; border: none; box-shadow: none; outline: none; color: @k_text; }
list.plain row:hover { background: alpha(@k_raised, 0.5); }
list.plain row:selected, list.plain row:selected:hover { background: @k_raised; color: @k_text; }
list.plain row:focus-visible { outline: 1px solid alpha(@k_accent, 0.6); outline-offset: -1px; }

/* compact list (detail and sessions) */
.litem { padding: 8px 12px; border-bottom: 1px solid @k_border; }
.litem:hover { background: alpha(@k_raised, 0.5); }
.litem.selected { background: @k_raised; }
button.session-trace-button { padding: 0; border-radius: 0; min-height: 0; }
.session-trace { padding: 0 0 12px 0; }
.litem.session-item { border-bottom: none; }
.session-trace .dot { min-width: 8px; min-height: 8px; }

/* call tree */
.tree-head { padding: 0; }
.tree-row { min-height: 40px; padding: 0 12px; border-top: 1px solid @k_border; }
.tree-row:hover { background: alpha(@k_raised, 0.5); }
.tree-row.selected { background: @k_raised; }
button.disclosure { min-width: 14px; min-height: 14px; padding: 0; background: transparent; border: none; box-shadow: none; color: @k_muted; }

/* content and kv */
.content-text { font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12px; color: @k_text2; }
.block-label { font-size: 11px; font-weight: 500; color: @k_muted; }
.kv-key { font-size: 12px; color: @k_muted; }
.kv-value { font-size: 12px; color: @k_text; }
.field { background: @k_field; border: 1px solid @k_border; border-radius: 4px; min-height: 38px; padding: 0 12px; }
.field label { font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 13px; }
dropdown > button, .select > button { min-height: 34px; padding: 0 10px 0 12px; background: @k_field; border: 1px solid @k_border; border-radius: 4px; box-shadow: none; color: @k_text; font-size: 13px; }
dropdown popover, .select popover, popover.menu { background: transparent; }
popover > contents { font-family: "Inter", "Inter Variable", sans-serif; font-size: 12px; background: @k_surface2; border: 1px solid @k_border; border-radius: 6px; box-shadow: none; padding: 6px; color: @k_text; }
popover listview { background: transparent; color: @k_text; }
popover listview > row { min-height: 30px; padding: 0 8px; border-radius: 4px; background: transparent; color: @k_text; }
popover listview > row:hover { background: @k_control; }
popover listview > row:selected { background: @k_select; color: @k_text; }
popover > arrow { background: @k_surface2; border: 1px solid @k_border; }
popover modelbutton, popover button.menuitem { min-height: 30px; padding: 0 10px; border-radius: 4px; background: transparent; border: none; box-shadow: none; color: @k_text; font-size: 12px; }
popover button.menuitem:hover { background: @k_control; }
popover button.menuitem.on { background: @k_select; }
popover .menu-section { font-size: 11px; color: @k_muted; padding: 6px 10px 2px 10px; }

/* switch and slider */
switch { background: @k_control; border: none; border-radius: 99px; box-shadow: none; min-width: 36px; min-height: 22px; padding: 0 2px; }
switch:checked { background: @k_accent; }
/* the design's switch is 40 px with its 18 px knob 2 px from the end: GTK makes it twice the slider's box (18) plus
   the trough's own padding (2 + 2) */
switch slider { background: @k_knob; border-radius: 99px; box-shadow: none; min-width: 16px; min-height: 16px; margin: 2px 0; border: 1px solid @k_knob_edge; }
/* Cota de disco: the text at the bar's end opens the limits; the bar only shows how much of the limit is used */
menubutton.quota-limit > button { min-height: 0; min-width: 0; padding: 0; background: transparent; border: none;
  box-shadow: none; color: @k_text; font-size: 12px; font-weight: 400; }
menubutton.quota-limit > button:hover { text-decoration: underline; }
scale { padding: 6px 0; }
scale trough { background: @k_control; border-radius: 3px; min-height: 6px; border: none; }
/* GTK rounds the knob's place down; `round-up` says it is nearer to the next pixel (widgets.rs, scale) */
scale.round-up slider { transform: translateX(1px); }
scale.round-up highlight { margin-right: 6px; }
scale highlight { background: @k_accent; border-radius: 3px; border: none; margin: 0 7px 0 0; min-height: 6px; }
/* the knob takes no width of its own: its centre is at value x width, and the fill ends where the knob begins */
scale slider { background: @k_knob; border-radius: 99px; min-width: 12px; min-height: 12px; margin: -5px -7px; box-shadow: none; border: 1px solid @k_slider_edge; background-clip: border-box; }

/* banners (avisos) */
.banner { background: @k_surface; border: 1px solid @k_border; border-radius: 6px; padding: 10px 12px; }
.banner.ok { border-color: @k_teal; }
.banner.warn { border-color: @k_gold; }
.banner.error { border-color: @k_coral; }
.banner.info { border-color: @k_blue; }
.banner.accent { border-color: @k_accent; }
.banner-icon { background: @k_surface2; border-radius: 6px; min-width: 32px; min-height: 32px; }
.banner-title { font-size: 13px; font-weight: 600; }
.banner-text { font-size: 12px; color: @k_text2; }
.ok-fg { color: @k_teal; }
.gold-fg { color: @k_gold; }
.over-river { background: @k_bg; }
.licence-note { padding: 6px 12px; }
button.size-pick { min-height: 18px; min-width: 0; padding: 5px 10px; border-radius: 4px; border: none; box-shadow: none; background: @k_control; color: @k_text; font-size: 12px; font-weight: 500; }
button.size-pick:checked { background: @k_accent; color: @k_accent_fg; font-weight: 600; }
button.size-pick:disabled { opacity: .45; }
.warn-fg { color: @k_gold; }
.error-fg { color: @k_coral; }
.info-fg { color: @k_blue; }
.accent-fg { color: @k_accent_text; }
/* an icon keeps the accent itself: the darker tone of the light theme is for text */
.accent-icon { color: @k_accent; }
.muted-fg { color: @k_muted; }
.neutral-fg { color: @k_text2; }

/* Where a line of text sits. The design centres a line in a box as tall as the rounded line (12 px text: 15 px) and
   keeps the half pixels of that centring; GTK rounds each widget to a whole pixel. So what is left between the two is
   one value per font size, and half a pixel more where the design's box has the other parity. Measured on the 54
   designs against the app itself (scripts/telas.json); it is the app's look, not something the captures add. */
label.t12, .kv-key, .kv-value, .card-title, .ds-name { transform: translateY(-0.15px); }
label.t10 { transform: translateY(-0.29px); }
label.title22, .ds-metric-value { transform: translateY(0.5px); }
.litem label.t11, .ds-note, .ds-metric-label, .ds-metric-note, .switch-sub, .card > label.dim.t11:not(.wrap), .tree-head label.t11,
.session-trace label.t11, .tight-lines { transform: translateY(0.49px); }
.chip label, label.chip { transform: translateY(0.49px); }
.app-title { transform: translateY(0.72px); }
.panel-title, .first-use-head, .first-use-text { transform: translateY(0.22px); }
.kbd, .searchbox entry > text > placeholder { transform: translateY(0.25px); }
.filterbox placeholder { transform: translateX(-0.35px); }
button label { transform: translateY(0.73px); }
.first-use-cards .first-use-head { transform: translate(-0.25px, 0.22px); }
/* (the design tool rounds this label's width up) */
button.btn.restart label { margin-right: 1px; }
/* and the row, against the right edge, ends 1 px further there */
window:not(.narrow-window) .banner.error button.btn.restart + button.btn { margin-right: -1px; }
.banner-title { transform: translateY(0.22px); }
.banner-text { transform: translateY(-0.15px); }
window:not(.narrow-window) .banner.warn .banner-title, window:not(.narrow-window) .banner.ok .banner-title,
window:not(.narrow-window) .banner.accent .banner-title,
window:not(.narrow-window) .banner.error:not(.contamination-banner) .banner-title { transform: translateY(0.73px); }
window:not(.narrow-window) .banner.warn .banner-text, window:not(.narrow-window) .banner.ok .banner-text,
window:not(.narrow-window) .banner.accent .banner-text,
window:not(.narrow-window) .banner.error:not(.contamination-banner) .banner-text { transform: translateY(0.36px); }
.banner.plain .banner-title { transform: translateY(0.2px); }
.banner.narrow .banner-text { transform: translateY(-0.2px); }
.page-header label.muted.t12, .trace-row > label.t12, .tree-row label.t12, .rules-page .card label.t12,
.rules-page label.card-title, .card.filters label.t12 { transform: translateY(0.85px); }
.tree-row label.t11 { transform: translateY(0.5px); }
.tree-row label.t10 { transform: translateY(0.71px); }
.ds-thead label.t12 { transform: translateY(0.98px); }
.page-header.flush label.muted.t12, .trow-button label,
menubutton.quota-limit label, .card.filters label.t12.as-set { transform: translateY(-0.15px); }
menubutton.pagesel label { transform: translateY(0.36px); }
.overview-todo label { transform: translate(0.35px, -0.15px); }
.overview-todo .icon-bleed.lock + label { transform: translate(-2px, -0.15px); }
.segmented button label, .ds-row > label.t12 { transform: none; }
.segmented button:nth-child(2):not(:last-child) label { transform: translateX(0.5px); }
.overview-todo > box { transform: translateY(2px); }
.more-filters label { transform: translateY(1.73px); }
.session-trace-button label.t12 { transform: translateY(1.85px); }
.chip.iconed label { transform: translate(0.33px, 0.49px); }
/* the design's check is 9.34 px wide, so the chips after one that has it start a third of a pixel later */
.chip.iconed ~ .chip { transform: translateX(0.34px); }
.litem .chip.iconed label, .panel-header .chip.iconed label { transform: translate(-0.07px, 0.49px); }
.chip.info .icon-bleed { transform: translate(0.5px, 0.5px); }
.panel-header .chip.info .icon-bleed + label { margin-right: 1px; }
.session-trace-button .chip label { transform: translateY(0.49px); }
.session-trace-button label.t11 { transform: translateY(1.48px); }
button.chip label { transform: translateY(0.49px); }
button.ds-tab label { transform: translateY(1.35px); }
button.empty-action { transform: translate(0.5px, -0.5px); }
button.empty-action label { transform: translateY(0.83px); }
.of-database button.empty-action { transform: translate(0.5px, -0.25px); }
label.empty-text { transform: translateY(0.36px); }
.empty-title { transform: translateX(0.5px); }
.empty-state.of-search .empty-title, .empty-state.of-shield .empty-title { transform: none; }
button.clear-filters { transform: translate(0.5px, -1px); }
button.clear-filters label { transform: translate(-0.5px, 0.72px); }
button.consents label { transform: translate(1px, 0.74px); }
.content-text { transform: translateY(0.32px); }
.content-chunk, .content-lines { transform: translateY(-0.24px); }
overlay > label.muted.t12 { transform: translateY(-0.65px); }
.narrow-window .page > .card label.muted.t12.wrap, .narrow-window .panel-header label.muted.t12.wrap { transform: translateY(0.28px); }
.field label { transform: translateY(-0.29px); }
/* controls the design centres on half a pixel */
.rail > button.nav, .rail > .divider, .rail > image { transform: translateX(0.5px); }
/* the icon that carries its half pixel inside is one pixel wider (and GTK makes it as much taller) */
.rail > image.half { margin-bottom: -1px; transform: translateX(1px); }
.chip .icon-bleed, .searchbox .icon-bleed, .half-down { transform: translateY(0.5px); }
.overview-todo .icon-bleed { transform: translate(0.5px, 0.5px); }
.overview-todo .icon-bleed.lock { transform: translate(-0.5px, 0.5px); }
.narrow-window .banner .banner-icon, window:not(.narrow-window) .banner.info .banner-icon,
.narrow-window .banner:not(.narrow) button.btn { transform: translateY(0.5px); }
.narrow-window .banner.info .banner-icon { transform: none; }
switch, .panel-header button.btn, .panel-header button.round, .session-trace .dot, .ds-dot, button.chip
  { transform: translateY(0.5px); }
.narrow-window .page > .card > switch { transform: none; }
.page-header .segmented { transform: translateY(-0.5px); }
.narrow-window .empty-state.of-search { transform: translateY(-0.6px); }
.empty-state.of-database .empty-title { transform: translate(0.5px, 0.25px); }
.empty-icon { transform: translateY(0.5px); }
.empty-icon.icon-doc { transform: translateY(0.36px); }
.empty-icon.icon-shield { transform: translateX(0.5px); }
.empty-icon.icon-database { transform: translate(0.5px, 0.86px); }
.empty-icon.magnifier { transform: translate(0.6px, 0.35px); }

/* skeleton, empty, toast, drawer */
.skeleton { background: @k_control; border-radius: 3px; }
.empty-title { font-size: 14px; font-weight: 600; }
.toast { background: @k_surface2; border: 1px solid @k_border; border-radius: 6px; padding: 8px 12px; }
.drawer { background: @k_surface; border-left: 1px solid @k_border; border-radius: 8px; }
.scrim { background: alpha(#0B0C10, 0.35); }
scrolledwindow, viewport { background: transparent; }
scrolledwindow undershoot, scrolledwindow overshoot { background: none; }
scrollbar { background: transparent; border: none; }
scrollbar slider { background: alpha(@k_muted, 0.35); border-radius: 99px; min-width: 6px; min-height: 6px; border: none; }
textview, textview text { background: @k_field; color: @k_text2; }

/* telas: conjuntos (lista de conjuntos, abas do conjunto, contaminação, tabelas, divisões, versões) */
.ds-item { padding: 10px 12px; border-bottom: 1px solid @k_border; }
.ds-name { font-size: 12px; font-weight: 500; color: @k_text; }
.ds-note { font-size: 11px; color: @k_muted; }
button.ds-tab { min-height: 0; min-width: 0; padding: 5px 10px 8px; border-radius: 4px; background: transparent; border: none; box-shadow: none; outline: none; color: @k_muted; font-size: 12px; font-weight: 400; }
button.ds-tab:hover { color: @k_text2; }
button.ds-tab:checked { background: @k_raised; color: @k_text; font-weight: 500; }
.card.ds-metric { padding: 11px 12px 12px; }
.ds-metric-label { font-size: 11px; color: @k_muted; }
.ds-metric-value { font-size: 22px; font-weight: 600; font-feature-settings: normal; }
.ds-metric-note { font-size: 11px; color: @k_dim; }
/* 28 px tall; the titles sit 1 px above the middle, as drawn */
.ds-thead { background: @k_sunken; min-height: 26px; padding: 0 12px 2px; border-radius: 0; }
.ds-thead label { font-size: 11px; font-weight: 500; color: @k_muted; }
.segmented.sample-filter button { padding-left: 4px; padding-right: 4px; }
.ds-row { min-height: 33px; padding: 0 12px; border-bottom: 1px solid @k_border; }
list.plain row.zebra { background: @k_surface2; }
list.plain row.zebra:selected { background: @k_raised; }
.ds-bar { border-radius: 3px; }
.ds-dot { border-radius: 99px; min-width: 8px; min-height: 8px; }
.ds-bar.train, .ds-dot.train { background: @k_accent; }
.ds-bar.validation, .ds-dot.validation { background: @k_teal; }
.ds-bar.eval, .ds-dot.eval { background: @k_gold; }
.ds-bar.none, .ds-dot.none { background: @k_raised; }

/* telas: rastros (lista, filtro, ingestão atrasada, carregando) */
/* a linha do desenho tem 34 px com a borda de baixo */
.trow.trace-row { min-height: 33px; }
/* o texto da linha fica 1 px acima do centro, como no desenho (os chips ficam no centro) */
.trow.trace-row > label { margin-bottom: 2px; }
/* conteúdo de fora: a linha inteira um tom acima (a seleção e o hover continuam por cima) */
list.plain row:not(:selected):not(:hover) > .trow.trace-row.tainted { background: @k_surface2; }
/* a busca do desenho: 180 px no total, o ícone a 7 px da borda */
.filterbox.trace-search { min-width: 165px; padding: 0 8px 0 7px; }
/* Todos · Candidatos · Contaminados: três abas iguais de 96 px nos 300 do desenho */
.segmented.trace-segment button { padding-left: 4px; padding-right: 4px; }
/* um filtro ligado se vê (o desenho marca o chip ligado com o contorno verde-água) */
button.chip:checked { background: @k_surface2; border-color: @k_teal; color: @k_teal; }
/* "Mais filtros" 1 px acima, sem mudar a altura da linha */
.more-filters { margin-top: -1px; margin-bottom: 1px; }

/* - */
/* - */

/* telas: rastro aberto (detalhe, em andamento, conteúdo grande) */
.tree-rows > .tree-row { min-height: 39px; }
.tree-rows > .tree-row:first-child { border-top: none; }
.tree-rows > .tree-row:last-child { border-bottom: 1px solid @k_border; }
.review-body { padding: 12px; }
.review-side .content-text { line-height: 16px; }
.review-side .pii-marker > .content-text { color: @k_teal; font-weight: 500; }
.review-side .pii-marker.chunk { margin: 0; }
.review-side .pii-marker.found { border-color: @k_coral; }
.review-side .pii-marker.found > .content-text { color: @k_coral; }
.queue-filters { padding: 12px; }
.litem.queue-item { padding: 10px 12px 9px; }
menubutton.bare > button { padding: 0; min-height: 0; min-width: 0; border: none; background: none; box-shadow: none; }
.pii-marker { color: @k_teal; background: @k_surface2; border: 1px solid @k_teal; border-radius: 4px; padding: 0 3px; margin: 0 2px; }
/* the observation card's lines at the design's pitch (1,21 × the size, which GTK rounds up a pixel per line: the
   card grew 4 px and pushed Pontuações down); the marker keeps its 18 px box */
.obs-card .block-label { line-height: 13px; }
.obs-card .content-text { line-height: 15px; }
.obs-card .pii-marker > .content-text { color: @k_teal; font-weight: 500; line-height: 16px; }
/* a marked or cut piece as the design lays it out: three-word chunks 3 px apart, each a 16 px line (traces.rs,
   content_text); the marker is one of the chunks, with no margins of its own */
/* 11.99 px: at 12 px Pango rounds each 7.2 px advance of the mono font up a little, so a chunk of 10 or 20 characters
   measured 72.002 px, was allocated 73 and pushed the next chunk 1 px right of the design */
.obs-card .content-text.content-chunk { line-height: 16px; font-size: 11.99px; }
.obs-card .pii-marker.chunk { margin: 0; }
/* plain content: the design's 16 px lines 4 px apart (a 20 px pitch); 20 px lines put 2 px above the first and below
   the last, which the margins take back */
.obs-card .content-text.content-lines { line-height: 20px; margin-top: -2px; margin-bottom: -2px; }
/* the inspector's two-line values (model, tools, prompt) at the design's 15 px pitch: the natural 14,52 put the second
   line half a pixel off */
.inspector-kv .kv-value { line-height: 15px; }
/* the narrow header's metadata, three lines of the design's 15 px; the pixel of margin keeps the header 44 px tall */
.detail-sub-wrapped { line-height: 15px; margin-bottom: -1px; }
/* the cascade's generation bars are the accent itself (light: #34CB79), not the accent's text colour (#248F55) */
.cascade-bar.accent-fg { color: @k_accent; }

/* - */
/* - */

/* telas: visão geral e primeiro uso */
button.overview-todo { margin-left: -2px; margin-right: -2px; }
/* the design's line boxes are its text sizes × 1.21, rounded (11 → 13, 13 → 16, 18 → 22, 22 → 27 px); GTK's hinted font
   metrics give one more pixel per line (14, 17, 23, 28): the multi-line and stacked texts of these screens take the
   design's, so their lines and the boxes around them land where the design's do */
.first-use-title { font-size: 18px; font-weight: 600; line-height: 22px; }
.first-use-head { font-size: 13px; font-weight: 600; line-height: 16px; }
.first-use-text { font-size: 13px; line-height: 16px; }
.first-use-steps .chip { margin-right: -4px; }
/* the 420 px cards sit on the page edge and 10 px apart: no theme padding around them */
.first-use-cards > flowboxchild { padding: 0; margin: 0; }
.banner-title { line-height: 16px; }
/* the metric cards: 12 px above and below (85 px in all, as the design's), figures as drawn (not tabular) */
.card.metric { padding-bottom: 12px; }
.metric .metric-label, .metric .metric-note { line-height: 13px; }
.metric .metric-value { line-height: 27px; font-feature-settings: normal; }

/* - */
/* - */

/* telas: configurações, prompts, gerações, pontuações, curadoria */
/* the settings cards that end in a slider: the design keeps 9 px under the knob (the scale has 6 px of its own) */
.card.slider-end { padding-bottom: 4px; }
/* the token note keeps the design's 13,3 px pitch (later than the wrap rules, so it wins over .wrap.t11) */
.tight-lines, .wrap.tight-lines { line-height: 13.3px; }
/* Configurações: the switch subtitles are one 11 px line whose 14 px row the cards' heights were measured with (the
   .wrap.t11 13 px would make every switch card 1 px shorter than the design) */
/* a switch row's one-line note keeps GTK's 14 px: the design's row pitch (45) was measured with it */
.wrap.switch-sub { line-height: 14px; }
/* prompts: the registry's rows have no divider; the comparison boxes what was added (removed: coral, struck) */
.litem.prompt-item { border-bottom: none; }
/* gerações: the design's rows are 34 px with their divider */
.trow.gen-row { min-height: 33px; }
.diff-box { min-height: 16px; border: 1px solid @k_teal; border-radius: 3px; padding: 0 3px; background: @k_surface2; }
.diff-box label { font-weight: 500; }
.diff-box.diff-added label { color: @k_teal; }
.diff-box.diff-removed { border-color: @k_coral; }
.diff-box.diff-removed label { color: @k_coral; text-decoration-line: line-through; }
.diff-line.diff-added { color: @k_teal; }
.diff-line.diff-removed { color: @k_coral; }
"#;

/// The full stylesheet for a theme.
pub fn css(light: bool) -> String {
    format!("{}{}", if light { LIGHT } else { DARK }, RULES)
}

/// Light when asked (`KALANGO_TRAIN_TEMA=claro`) or when the system says so; dark otherwise (the KalangoOS
/// default). The window does not follow live changes yet.
pub fn wants_light() -> bool {
    match std::env::var("KALANGO_TRAIN_TEMA").ok().as_deref() {
        Some("claro" | "light") => return true,
        Some("escuro" | "dark") => return false,
        _ => {}
    }
    gtk::Settings::default().is_some_and(|s| {
        use gtk::prelude::ObjectExt;
        let prefer_dark: bool = s.property("gtk-application-prefer-dark-theme");
        let theme: Option<String> = s.property("gtk-theme-name");
        !prefer_dark && theme.is_some_and(|t| t.to_ascii_lowercase().contains("light"))
    })
}

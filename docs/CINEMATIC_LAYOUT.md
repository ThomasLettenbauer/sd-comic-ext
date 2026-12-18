# Cinematic landscape assembly

`cinematic_landscape` is a native comic assembly profile for square, 4:3, and wide generated art. It keeps the authored story pages intact and composes each page as a 3:2 landscape canvas.

The profile chooses among full-bleed panels, staggered aspect-matched insets, asymmetric diptychs, and offset mosaics. It does not create separate caption ribbons or replace typography: every panel still passes through `render_panel_lettering`, so dialogue, captions, effects, Font Editor families, anchors, sizes, colors, and custom fonts work exactly as they do in classic assembly.

## Use it in the UI

Choose **Cinematic landscape - aspect adaptive** under **Assembly profile** on either the Comic tab or the standalone Assembly tab.

## Use it in a script

Add a top-level profile key and assemble normally:

```json
{
  "title": "My comic",
  "layout_profile": "cinematic_landscape",
  "pages": []
}
```

Existing per-page `layout` values remain meaningful. `t_top`, `t_bottom`, `l_left`, and `l_right` control the direction of the overlaid composition; `grid_2x2` becomes an alternating weighted mosaic; `splash` becomes a full-bleed landscape page.

Use the Font Editor for all story lettering. Square and 4:3 panels are normally used as insets close to their native aspect, while wide panels provide visual continuity as backdrops or broad tiles.

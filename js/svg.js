// Shared by the browser (js/app.js) and the server (api/alan.js), so both apply the same rules.
// Allow-list, not a block-list: every tag and attribute must be known-safe drawing markup.
const SVG_TAGS = new Set(['svg', 'g', 'path', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'text', 'tspan', 'defs', 'marker', 'title', 'desc', 'lineargradient', 'stop']);
const SVG_ATTRS = /^(viewbox|xmlns|width|height|x|y|x1|x2|y1|y2|cx|cy|r|rx|ry|d|points|fill|stroke|stroke-width|stroke-dasharray|stroke-linecap|stroke-linejoin|opacity|fill-opacity|stroke-opacity|font-size|font-weight|font-family|text-anchor|dominant-baseline|transform|id|class|marker-end|marker-start|markerwidth|markerheight|refx|refy|orient|offset|stop-color|dx|dy|role|aria-label|preserveaspectratio|markerunits|letter-spacing|fill-rule|clip-rule|stroke-miterlimit|font-style)$/;
export function SAFE_SVG(svg) {
  if (typeof svg !== 'string' || svg.length > 12000 || !/^<svg[\s\S]*<\/svg>$/.test(svg.trim())) return false;
  if (/<!|<\?|&#|javascript:|data:|url\s*\(\s*['"]?\s*(?!#)/i.test(svg)) return false;
  for (const t of svg.matchAll(/<\/?\s*([a-zA-Z][\w:-]*)([^>]*)>/g)) {
    if (!SVG_TAGS.has(t[1].toLowerCase())) return false;
    for (const a of t[2].matchAll(/([^\s=/]+)\s*=/g)) if (!SVG_ATTRS.test(a[1].toLowerCase())) return false;
  }
  return true;
}

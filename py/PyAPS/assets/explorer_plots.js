/* Prepares every Plotly figure before it is drawn.
 *
 * Dash hands each figure to Plotly.react. This file puts one step in front of it:
 *   - arrays that several traces share arrive once (apsPlot/live.py) and are put in place here;
 *   - the colours of the page theme are part of the first drawing, so a plot is drawn once and not again for its colours;
 *   - the reader's own choices for spectra (smoothing, full flux range, keep the zoom) are applied, without asking the server.
 * The figure that Dash holds is never changed.
 */
(function () {
  "use strict";
  var DARK_LINE = "#94a3b8", DARK_BORDER = "rgba(148,163,184,0.55)";  // for lines that are (nearly) black on paper
  var DARK_BLUE = "#60a5fa";
  var choices = { smooth: 1, full: false, keep: false };  // set by the controls above the plots

  // ---- theme -------------------------------------------------------------------------------------------------------------------
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  function rgb(c) {
    if (typeof c !== "string") return null;
    if (c === "black") return [0, 0, 0];
    if (c === "navy") return [0, 0, 128];
    var m = /^#([0-9a-f]{6})$/i.exec(c);
    if (m) { var n = parseInt(m[1], 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
    m = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i.exec(c);
    return m ? [+m[1], +m[2], +m[3]] : null;
  }
  function luminance(c) { var v = rgb(c); return v ? (0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]) / 255 : null; }
  function nearBlack(c) { var l = luminance(c); return l !== null && l < 0.22; }
  function isDark() { var l = luminance(css("--pyaps-paper")); return l !== null && l < 0.5; }
  function fade(c, a) { var v = rgb(c); return v ? "rgba(" + v.join(",") + "," + a + ")" : c; }

  // behind text that lies on a spectrum
  function behind(dark) { return fade(css(dark ? "--pyaps-paper-raised" : "--pyaps-paper"), 0.75); }

  function template(dark) {
    var paper = css(dark ? "--pyaps-paper-raised" : "--pyaps-paper"), ink = css("--pyaps-ink"), raised = css("--pyaps-paper-raised");
    var strong = css("--pyaps-line-strong");
    var axis = { gridcolor: dark ? fade(strong, 0.72) : css("--pyaps-line"), linecolor: strong, zerolinecolor: strong, tickcolor: strong };
    return { layout: {
      paper_bgcolor: paper, plot_bgcolor: paper, font: { color: ink }, xaxis: axis, yaxis: axis,
      legend: { bgcolor: raised, bordercolor: strong, font: { color: ink } }, hoverlabel: { bgcolor: raised, font: { color: ink } },
    } };
  }
  var axis3d = { gridcolor: "#dbe2e8", linecolor: "#c7d3de", zerolinecolor: "#c7d3de", backgroundcolor: "#ffffff", color: "#1a2733" };
  // the 3D cube stays on white in every theme (asked for by the users)
  var TEMPLATE_3D = { layout: { paper_bgcolor: "#ffffff", font: { color: "#1a2733" }, scene: { xaxis: axis3d, yaxis: axis3d, zaxis: axis3d } } };

  // The colours of the figure as the server made it; `colours` turns them into those of a theme.
  function original(fig) {
    return {
      line: fig.data.map(function (t) { return t.line && t.line.color; }),
      border: fig.data.map(function (t) { return t.marker && t.marker.line && t.marker.line.color; }),
      opacity: (fig.layout.shapes || []).map(function (s) { return s.opacity; }),
      note: (fig.layout.annotations || []).map(function (a) { return a.font && a.font.color; }),
    };
  }
  function colours(was, dark) {
    var swap = function (to) { return function (c) { return !dark ? c : c === "blue" ? DARK_BLUE : nearBlack(c) ? to : c; }; };
    return {
      line: was.line.map(swap(DARK_LINE)), border: was.border.map(swap(DARK_BORDER)), note: was.note.map(swap(css("--pyaps-ink"))),
      opacity: was.opacity.map(function (o) { return dark && o > 0 && o <= 0.2 ? Math.min(0.5, o * 2.2) : o; }),
    };
  }

  // ---- arrays -----------------------------------------------------------------------------------------------------------------
  function decode(spec) {
    var text = atob(spec.bdata), bytes = new Uint8Array(text.length);
    for (var i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
    return spec.dtype === "f4" ? new Float32Array(bytes.buffer) : new Float64Array(bytes.buffer);
  }

  // Mean of n samples around each sample; samples without a value stay without one and do not count.
  function smoothed(y, n) {
    var half = (n - 1) / 2, out = new Float32Array(y.length), sum = 0, count = 0;
    var add = function (i, sign) { if (i >= 0 && i < y.length && y[i] === y[i]) { sum += sign * y[i]; count += sign; } };
    for (var j = 0; j < half; j++) add(j, 1);
    for (var i = 0; i < y.length; i++) {
      add(i + half, 1);
      add(i - half - 1, -1);
      out[i] = y[i] === y[i] ? sum / count : NaN;
    }
    return out;
  }

  // ---- the selection in the additional maps ---------------------------------------------------------------------------------------
  // The outline of the selected bin, or a ring around the selected target. Shapes are redrawn on their own, the map is not.
  var selected = null;

  function selectionShapes(gd) {
    var trace = gd._fullData && gd._fullData[0], ids = trace && trace.customdata;
    if (selected === null || selected === undefined || !ids) return [];
    var path = "", ring = null;
    if (trace.type === "heatmap") {
      var at = function (row, col) { return ids[row] && ids[row][col] === selected; };
      for (var r = 0; r < ids.length; r++) {
        for (var c = 0; c < ids[r].length; c++) {
          if (!at(r, c)) continue;
          var x0 = trace.x0 + (c - 0.5) * trace.dx, x1 = x0 + trace.dx, y0 = trace.y0 + (r - 0.5) * trace.dy, y1 = y0 + trace.dy;
          if (!at(r - 1, c)) path += "M" + x0 + "," + y0 + "L" + x1 + "," + y0;
          if (!at(r + 1, c)) path += "M" + x0 + "," + y1 + "L" + x1 + "," + y1;
          if (!at(r, c - 1)) path += "M" + x0 + "," + y0 + "L" + x0 + "," + y1;
          if (!at(r, c + 1)) path += "M" + x1 + "," + y0 + "L" + x1 + "," + y1;
        }
      }
      if (path) ring = { type: "path", path: path };
    } else {
      var i = Array.prototype.indexOf.call(ids, selected);
      if (i >= 0) {
        ring = { type: "circle", xsizemode: "pixel", ysizemode: "pixel", xanchor: trace.x[i], yanchor: trace.y[i], x0: -8, x1: 8, y0: -8, y1: 8 };
      }
    }
    // a dark line under a bright one is visible on every colour
    return !ring ? [] : [["#10202c", 4.5], ["#ff4fd8", 2]].map(function (s) {
      return Object.assign({ line: { color: s[0], width: s[1] } }, ring);
    });
  }

  function mark(gd) {
    if (gd._fullLayout && gd.closest('[id*="extra-map-graph"]')) loaded.relayout(gd, { shapes: selectionShapes(gd) });
  }

  function select(item) {
    selected = item;
    plots().forEach(mark);
  }

  // ---- one figure ---------------------------------------------------------------------------------------------------------------
  function prepare(gd, fig) {
    var data = fig.data || [], layout = Object.assign({}, fig.layout);
    var packed = layout.meta && layout.meta.pyaps;
    var arrays = packed && packed.map(decode), smooth = {};
    var dark = isDark(), was = original({ data: data, layout: layout }), now = colours(was, dark);
    data = data.map(function (trace, i) {
      var t = Object.assign({}, trace);
      if (arrays) {
        ["x", "y"].forEach(function (k) {
          if (t[k] && t[k].pyaps !== undefined) t[k] = arrays[t[k].pyaps];
        });
        if (choices.smooth > 1 && trace.y && trace.y.pyaps !== undefined && isMeasured(trace)) {
          var key = trace.y.pyaps;
          t.y = smooth[key] = smooth[key] || smoothed(arrays[key], choices.smooth);
          t.name = trace.name + " (mean of " + choices.smooth + " samples)";
        }
      }
      if (now.line[i] !== was.line[i]) t.line = Object.assign({}, t.line, { color: now.line[i] });
      if (now.border[i] !== was.border[i]) {
        t.marker = Object.assign({}, t.marker, { line: Object.assign({}, t.marker.line, { color: now.border[i] }) });
      }
      return t;
    });
    if (layout.shapes) layout.shapes = layout.shapes.map(function (s, i) { return Object.assign({}, s, { opacity: now.opacity[i] }); });
    if (layout.annotations) {
      layout.annotations = layout.annotations.map(function (a, i) {
        a = Object.assign({}, a);
        if (now.note[i] !== was.note[i]) a.font = Object.assign({}, a.font, { color: now.note[i] });
        if (arrays) a.bgcolor = behind(dark);
        return a;
      });
    }
    var scene = !!layout.scene;
    layout.template = scene ? TEMPLATE_3D : template(dark);
    if (arrays) {
      delete layout.meta;
      Object.keys(layout).forEach(function (name) {
        if (!/^[xy]axis\d*$/.test(name)) return;
        var axis = layout[name] = Object.assign({}, layout[name]);
        if (choices.full && name[0] === "y" && axis.range) { delete axis.range; axis.autorange = true; }
      });
      if (choices.keep) keepZoom(layout, data);
    }
    gd.__pyaps = { was: was, dark: dark, scene: scene, figure: fig, spectrum: !!arrays };
    return Object.assign({}, fig, { data: data, layout: layout });
  }

  // The measured spectrum, not a model, a residual or the inverse variance.
  function isMeasured(trace) { return trace.mode === "lines" && trace.meta === "measured"; }

  // The wavelength ranges that the reader has zoomed to, by axis. They stay for the next target where its panel covers them. Dash may
  // make a new plot for that, so they are not read from the old one.
  var zoom = {};

  function remember(gd) {
    if (!gd.__pyaps || !gd.__pyaps.spectrum) return;
    zoom = {};
    Object.keys(gd._fullLayout).forEach(function (name) {
      var axis = gd._fullLayout[name];
      if (/^xaxis\d*$/.test(name) && !axis.autorange) zoom[name] = axis.range.slice();
    });
  }

  function keepZoom(layout, data) {
    Object.keys(zoom).forEach(function (name) {
      var kept = zoom[name], trace = data.filter(function (t) { return (t.xaxis || "x") === name.replace("axis", ""); })[0];
      if (!layout[name] || layout[name].range || !trace || !trace.x) return;
      if (Math.min(kept[0], kept[1]) < trace.x[0] - 50 || Math.max(kept[0], kept[1]) > trace.x[trace.x.length - 1] + 50) return;
      layout[name].range = kept.slice();
      layout[name].autorange = false;
    });
  }

  function wrap(plotly) {
    if (!plotly || plotly.__pyapsWrapped) return plotly;
    ["react", "newPlot"].forEach(function (name) {
      var draw = plotly[name];
      plotly[name] = function (target, fig, layout, config) {
        var gd = typeof target === "string" ? document.getElementById(target) : target;
        var whole = Array.isArray(fig) ? { data: fig, layout: layout, config: config } : fig;
        if (!gd || !whole || !whole.data) return draw.apply(this, arguments);
        try {
          whole = prepare(gd, whole);
        } catch (e) {
          console.error("PyAPS: preparing a plot failed: " + e);
        }
        return Promise.resolve(draw.call(this, gd, whole)).then(function (done) {
          if (selected !== null) mark(gd);
          if (!gd.__pyapsListens && gd.on) {
            gd.__pyapsListens = true;
            gd.on("plotly_relayout", function () { remember(gd); });
          }
          return done;
        });
      };
    });
    plotly.__pyapsWrapped = true;
    return plotly;
  }
  var loaded = wrap(window.Plotly);
  Object.defineProperty(window, "Plotly", {
    configurable: true, enumerable: true,
    get: function () { return loaded; },
    set: function (value) { loaded = wrap(value); },
  });

  function plots() { return Array.prototype.slice.call(document.querySelectorAll(".js-plotly-plot")); }

  // Another page theme: new colours for the plots on the page, zoom and camera stay.
  function retheme() {
    var dark = isDark();
    plots().forEach(function (gd) {
      var p = gd.__pyaps;
      if (!p || p.scene || p.dark === dark || !gd._fullLayout) return;
      p.dark = dark;
      var now = colours(p.was, dark), relayout = { template: template(dark) }, which = [];
      now.opacity.forEach(function (o, i) { if (o !== undefined) relayout["shapes[" + i + "].opacity"] = o; });
      now.note.forEach(function (c, i) { if (c !== undefined) relayout["annotations[" + i + "].font.color"] = c; });
      if (p.spectrum) now.note.forEach(function (_, i) { relayout["annotations[" + i + "].bgcolor"] = behind(dark); });
      gd.data.forEach(function (_, i) { which.push(i); });
      var restyle = {};
      if (now.line.some(Boolean)) restyle["line.color"] = now.line;
      if (now.border.some(Boolean)) restyle["marker.line.color"] = now.border;
      loaded.update(gd, restyle, relayout, which);
    });
  }

  // ---- the reader's choices ------------------------------------------------------------------------------------------------------
  function choose(changes) {
    var before = JSON.stringify(choices);
    Object.assign(choices, changes);
    if (JSON.stringify(choices) === before) return;
    var was = JSON.parse(before);
    if (was.smooth === choices.smooth && was.full === choices.full) return;  // "keep the zoom" counts from the next target on
    var keep = choices.keep;
    choices.keep = true;  // the same target: never lose the zoom for a change of the drawing
    plots().forEach(function (gd) { if (gd.__pyaps && gd.__pyaps.spectrum) loaded.react(gd, gd.__pyaps.figure); });
    choices.keep = keep;
  }

  window.PyAPSPlots = { retheme: retheme, choose: choose, select: select };
})();

/* The sky map of aps_explorer.py: Aladin Lite with the fibres or spaxels of the dataset on it.
 *
 * window.PyAPSSky.target(target, showImage)  where the map of a dataset starts; creates it the first time
 * window.PyAPSSky.select(item)               mark a fibre or bin and go there
 * window.PyAPSSky.points(data)               the points and their colours (see _aladin_catalog_payload in aps_explorer.py)
 * window.PyAPSSky.exposures(data)            the fibres of the single exposures of a stack
 * window.PyAPSSky.showExposures(files)       which of those are visible
 *
 * All points of a dataset are one Aladin catalogue whose drawing function looks up the colour of each point. A new colour range,
 * scale or quantity therefore only replaces an array and redraws; nothing is built again, whatever the number of points.
 *
 * The map starts on an empty sky served by the explorer itself, so it appears at once and works without any sky server. The DSS
 * image is asked for only while its box is ticked: from the copy on the explorer's own server if there is one, else from the first
 * outside server that answers. Opened from weaveOR, the page never asks an outside server, which would learn the observed field
 * (data-outside="no" on the box of the map; the page's Content-Security-Policy refuses it as well), and the parts of Aladin that
 * need one are left out.
 */
(function () {
  "use strict";

  var DSS = [
    { name: "ESA Sky mirror", url: "https://skies.esac.esa.int/DSSColor" },
    { name: "CDS", url: "https://alasky.cds.unistra.fr/DSS/DSSColor" }
  ];
  var MARKER_PX = 4;         // radius of a point that is not drawn at its true size
  var MIN_TRUE_PX = 1.5;     // a true-size shape never gets smaller than this
  var CLICK_PX = 9;          // a click this close to a point selects it
  var NO_VALUE = 255;        // colour level of a point without a (finite) value
  var NO_VALUE_COLOUR = "rgba(150,150,150,0.45)";

  var aladin = null, library = null, wanted = null, showImage = false, image = null;
  var points = null, selected = null, exposures = {}, exposureData = null, visibleFiles = null;

  function fail(what, e) { console.error("PyAPS: " + what + " failed: " + e); }

  function decode(text, Type) {
    var raw = atob(text), bytes = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) { bytes[i] = raw.charCodeAt(i); }
    return new Type(bytes.buffer);
  }

  // ------------------------------------------------------------------ the map

  function loadLibrary() {
    if (!library) {
      library = new Promise(function (resolve, reject) {
        var script = document.createElement("script");
        script.src = window.PYAPS_ALADIN_URL || "assets/vendor/aladin.js";
        script.onload = function () { window.A.init.then(resolve, reject); };
        script.onerror = function () { reject(new Error("not reachable")); };
        document.head.appendChild(script);
      });
      library.catch(function (e) {
        library = null;  // the next target tries again
        fail("loading the sky map library", e);
        var div = document.getElementById("aladin-div");
        if (div && !aladin) {
          div.textContent = "Could not load the sky map library. Try to reload the page; if this keeps happening, contact your " +
            "PyAPS administrator.";
          div.style.padding = "20px";
        }
      });
    }
    return library;
  }

  function whenLaidOut(div, then, tries) {
    // Aladin takes the size of its box when it is created, so the box must have one
    var box = div.getBoundingClientRect();
    if (box.width >= 5 && box.height >= 5) { then(); return; }
    if (tries > 0) { requestAnimationFrame(function () { whenLaidOut(div, then, tries - 1); }); }
  }

  function mayAskOthers() { return document.getElementById("aladin-div").dataset.outside !== "no"; }

  function imageSources() {
    var own = document.getElementById("aladin-div").dataset.sky;
    return (own ? [{ name: "this server", url: new URL(own, document.baseURI).href }] : []).concat(mayAskOthers() ? DSS : []);
  }

  function create(div) {
    if (aladin || !wanted) { return; }
    aladin = window.A.aladin("#aladin-div", {
      target: wanted.ra + " " + wanted.dec,
      fov: wanted.fov || 0.1,
      survey: new URL("_static/sky", document.baseURI).href,
      cooFrame: "ICRS",
      projection: "SIN",
      showCooGridControl: true,
      showLayersControl: mayAskOthers(),  // it looks up surveys, catalogues and names elsewhere
      log: false,  // Aladin would send the position and the address of this page to its makers
      showFullscreenControl: false  // it leaves the box of the map and breaks the page
    });
    window._aladinInstance = aladin;
    // The event gives the sky position; the nearest point is looked up here. So a click anywhere inside a spaxel or fibre that is
    // drawn large selects it, and shapes of single exposures never get in the way.
    aladin.on("click", function (e) {
      if (!e || e.isDragging || !points) { return; }
      var i = nearest(e.ra, e.dec);
      if (i >= 0) { window.dash_clientside.set_props("selected-item", { data: points.items[i] }); }
    });
    if (points) { drawPoints(); }
    if (exposureData) { drawExposures(); }
    applyImage();
  }

  function target(t, imageBox) {
    var div = document.getElementById("aladin-div");
    if (!div) { return; }
    if (!div._pyapsNoCentring) {
      // Aladin centres the map on a double click; people asked for that to go
      div._pyapsNoCentring = true;
      div.addEventListener("dblclick", function (e) { e.stopPropagation(); e.preventDefault(); }, true);
    }
    showImage = !!(imageBox && imageBox.indexOf("show") !== -1);
    if (!t || t.ra === undefined || t.ra === null) { applyImage(); return; }
    var other = !wanted || t.fov !== wanted.fov, moved = other || t.ra !== wanted.ra || t.dec !== wanted.dec;
    wanted = t;
    if (aladin) {
      if (other && t.fov) { aladin.setFov(t.fov); }  // another dataset; otherwise the zoom stays as the user has it
      if (moved) { aladin.gotoRaDec(t.ra, t.dec); }
      applyImage();
      return;
    }
    loadLibrary().then(function () { whenLaidOut(div, function () { create(div); }, 120); }, function () {});
  }

  // ------------------------------------------------------------------ the sky image

  function note(text) {
    var el = document.getElementById("aladin-image-note");
    if (el) { el.textContent = text; }
  }

  function firstAnswering(sources) {
    if (!sources.length) { return Promise.reject(new Error(
      mayAskOthers() ? "no sky image server can be reached from this browser" : "not available on this server")); }
    var stop = new AbortController(), timer = setTimeout(function () { stop.abort(); }, 4000);
    return fetch(sources[0].url + "/properties", { mode: "cors", signal: stop.signal }).then(function (r) {
      clearTimeout(timer);
      if (!r.ok) { throw new Error("status " + r.status); }
      return sources[0];
    }).catch(function () { clearTimeout(timer); return firstAnswering(sources.slice(1)); });
  }

  function applyImage() {
    if (!aladin) { return; }
    if (showImage && !image) {
      image = firstAnswering(imageSources()).then(function (source) {
        aladin.setBaseImageLayer(source.url);
        note("");
        console.info("PyAPS: DSS image from " + source.name);
        setOpacity(20);
      });
      image.catch(function (e) { image = null; note("DSS image: " + e.message); });
      return;
    }
    if (image) { image.then(function () { setOpacity(20); }, function () {}); }
  }

  function setOpacity(tries) {
    var layer = aladin.getBaseImageLayer && aladin.getBaseImageLayer();
    if (layer && layer.setOpacity) { layer.setOpacity(showImage ? 1 : 0); }
    else if (tries > 0) { setTimeout(function () { setOpacity(tries - 1); }, 200); }  // its description is still being loaded
  }

  // ------------------------------------------------------------------ the points

  function redraw() {
    if (points && points.layer) { points.layer.reportChange(); }
  }

  function pixelsPerDegree(view) { return view.width / view.fov[0]; }

  function shape(ctx, square, x, y, r) {
    ctx.beginPath();
    if (square) { ctx.rect(x - r, y - r, 2 * r, 2 * r); } else { ctx.arc(x, y, r, 0, 2 * Math.PI); }
  }

  function radius(view) {
    var p = points;
    if (!p.size || !(p.trueSize || p.square)) { return MARKER_PX; }
    // spaxels tile the field: drawn at their size the map reads as an image. The half pixel closes the seams.
    return Math.max(MIN_TRUE_PX, p.size * pixelsPerDegree(view) + (p.square ? 0.5 : 0));
  }

  function drawPoint(source, ctx, view) {
    var p = points, level = p.levels[source.data.i], r = radius(view);
    ctx.fillStyle = level === NO_VALUE ? NO_VALUE_COLOUR : p.lut[level];
    shape(ctx, p.square, source.x, source.y, r);
    ctx.fill();
    if (!p.square) { ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.lineWidth = 0.7; ctx.stroke(); }
  }

  // The selected fibre gets a double ring; of a selected bin the outline of all its spaxels is drawn. Dark and bright line together
  // stand out on every colour and every image.
  function drawMark(source, ctx, view) {
    var p = points, r = radius(view), x = source.x, y = source.y;
    if (!p.square) { r = Math.max(r + 2, 6); }
    [["#000000", 4.5], ["#ff2bd6", 2]].forEach(function (style) {
      ctx.strokeStyle = style[0]; ctx.lineWidth = style[1];
      if (!p.square) { shape(ctx, false, x, y, r); ctx.stroke(); return; }
      ctx.beginPath();
      source.data.sides.forEach(function (free, k) {
        if (!free) { return; }
        var c = [[-1, -1, 1, -1], [1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1]][k];  // north, west, south, east; x grows to the west
        ctx.moveTo(x + c[0] * r, y + c[1] * r); ctx.lineTo(x + c[2] * r, y + c[3] * r);
      });
      ctx.stroke();
    });
  }

  function marked() {
    var out = [], p = points;
    for (var i = 0; p && i < p.items.length; i++) { if (p.items[i] === selected) { out.push(i); } }
    return out;
  }

  function drawSelection() {
    if (!aladin || !points) { return; }
    try {
      if (points.mark) { aladin.removeLayer(points.mark); points.mark = null; }
      var list = marked(), p = points;
      if (!list.length) { return; }
      var cos = Math.cos(p.dec[list[0]] * Math.PI / 180), step = 2 * (p.size || 0), near = 0.5 * step;
      var at = function (i, dRa, dDec) {
        return list.some(function (k) {
          return Math.abs((p.ra[k] - p.ra[i]) * cos - dRa) < near && Math.abs(p.dec[k] - p.dec[i] - dDec) < near;
        });
      };
      var layer = window.A.catalog({ name: "PyAPS selected", shape: drawMark });
      layer.addSources(list.map(function (i) {
        var sides = p.square && list.length < 3000 ? [!at(i, 0, step), !at(i, -step, 0), !at(i, 0, -step), !at(i, step, 0)] : [1, 1, 1, 1];
        return window.A.source(p.ra[i], p.dec[i], { sides: sides });
      }));
      aladin.addCatalog(layer);
      p.mark = layer;
    } catch (e) { fail("marking the selected point", e); }
  }

  function drawPoints() {
    try {
      if (points.layer) { return; }
      var layer = window.A.catalog({ name: "PyAPS", sourceSize: 2 * MARKER_PX, shape: drawPoint });
      var sources = [];
      for (var i = 0; i < points.items.length; i++) { sources.push(window.A.source(points.ra[i], points.dec[i], { i: i })); }
      layer.addSources(sources);
      aladin.addCatalog(layer);
      points.layer = layer;
      drawSelection();
    } catch (e) { fail("drawing the points", e); }
  }

  function setPoints(data) {
    if (!data || !data.lut) { return; }
    if (data.ra) {
      try {
        if (points && points.layer) { aladin.removeLayer(points.layer); }
        if (points && points.mark) { aladin.removeLayer(points.mark); }
      } catch (e) { fail("removing the old points", e); }
      points = { key: data.key, items: decode(data.items, Int32Array), ra: decode(data.ra, Float64Array),
                 dec: decode(data.dec, Float64Array), layer: null, mark: null };
    }
    if (!points || points.key !== data.key) { return; }  // colours of a dataset this page does not show (any more)
    points.levels = decode(data.levels, Uint8Array);
    points.lut = data.lut;
    points.square = data.square;
    points.size = data.size_deg;
    points.trueSize = data.true_size;
    if (aladin) { drawPoints(); redraw(); }
  }

  function select(item) {
    if (item === null || item === undefined || item === selected) { return; }
    selected = item;
    drawSelection();
    var list = marked(), ra = 0, dec = 0;
    if (!aladin || !list.length) { return; }
    list.forEach(function (i) { ra += points.ra[i] - points.ra[list[0]]; dec += points.dec[i]; });
    aladin.gotoRaDec(points.ra[list[0]] + ra / list.length, dec / list.length);
  }

  function nearest(ra, dec) {
    var box = document.getElementById("aladin-div").getBoundingClientRect(), fov = aladin.getFov();
    var perDegree = box.width / fov[0], cos = Math.cos(dec * Math.PI / 180), best = -1, least = Infinity;
    for (var i = 0; i < points.ra.length; i++) {
      var dx = Math.abs(points.ra[i] - ra), dy = points.dec[i] - dec;
      if (dx > 180) { dx = 360 - dx; }
      dx *= cos;
      var d = dx * dx + dy * dy;
      if (d < least) { least = d; best = i; }
    }
    var reach = Math.max(CLICK_PX / perDegree, (points.size || 0) * (points.square ? Math.SQRT2 : 1));
    return Math.sqrt(least) <= reach ? best : -1;
  }

  // ------------------------------------------------------------------ single exposures of a stack

  function drawExposures() {
    try { Object.keys(exposures).forEach(function (f) { aladin.removeLayer(exposures[f]); }); }
    catch (e) { fail("removing the old exposures", e); }
    exposures = {};
    if (!exposureData || !exposureData.files) { return; }
    var radius = exposureData.radius_deg, lut = exposureData.lut;
    exposureData.files.forEach(function (f) {
      try {
        var ra = decode(f.ra, Float64Array), dec = decode(f.dec, Float64Array), levels = decode(f.levels, Uint8Array), sources = [];
        var layer = window.A.catalog({ name: f.file, shape: function (s, ctx, view) {
          var level = levels[s.data.k];
          ctx.strokeStyle = level === NO_VALUE ? NO_VALUE_COLOUR : lut[level];
          ctx.lineWidth = 1;
          shape(ctx, false, s.x, s.y, Math.max(MIN_TRUE_PX, radius * pixelsPerDegree(view)));
          ctx.stroke();
        } });
        for (var k = 0; k < ra.length; k++) { sources.push(window.A.source(ra[k], dec[k], { k: k })); }
        layer.addSources(sources);
        aladin.addCatalog(layer);
        exposures[f.file] = layer;
      } catch (e) { fail("drawing the exposure " + f.file, e); }
    });
    applyVisible();
  }

  function applyVisible() {
    Object.keys(exposures).forEach(function (f) {
      if (visibleFiles === null || visibleFiles.indexOf(f) !== -1) { exposures[f].show(); } else { exposures[f].hide(); }
    });
  }

  window.PyAPSSky = {
    target: target,
    select: select,
    points: setPoints,
    exposures: function (data) { exposureData = data; visibleFiles = null; if (aladin) { drawExposures(); } },
    showExposures: function (files) { visibleFiles = files || []; if (aladin) { applyVisible(); } },
    state: function () { return { aladin: aladin, points: points, exposures: exposures }; }
  };
})();

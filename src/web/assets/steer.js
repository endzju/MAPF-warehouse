// Plotly drops clicks while the map is redrawn. Read the pointer ourselves.
document.addEventListener(
    "pointerdown",
    (event) => {
        const editor = document.querySelector("#warehouse-editor-graph");
        const graph = document.querySelector("#warehouse-graph") || editor;
        const plot = graph && graph.querySelector(".js-plotly-plot");
        if (!plot || !plot._fullLayout || !graph.contains(event.target)) {
            return;
        }
        if (!window.dash_clientside) {
            return;
        }
        const layer = plot.querySelector(".nsewdrag");
        if (!layer) {
            return;
        }
        const box = layer.getBoundingClientRect();
        const xAxis = plot._fullLayout.xaxis;
        const yAxis = plot._fullLayout.yaxis;
        const x =
            xAxis.range[0] +
            ((event.clientX - box.left) / box.width) *
                (xAxis.range[1] - xAxis.range[0]);
        // range[1] is the top of the plot: y = 0 is the first row.
        const y =
            yAxis.range[1] +
            ((event.clientY - box.top) / box.height) *
                (yAxis.range[0] - yAxis.range[1]);

        let customdata = [Math.round(x), Math.round(y)];
        const storeId = editor ? "wh-map-click" : "map-click";
        const robots = editor
            ? null
            : (plot.data || []).find(
                  (trace) =>
                      trace.customdata &&
                      trace.customdata.length &&
                      typeof trace.customdata[0] === "number"
              );
        if (robots) {
            let nearest = null;
            let nearestDistance = 0.45;
            for (let i = 0; i < robots.x.length; i++) {
                const distance = Math.hypot(robots.x[i] - x, robots.y[i] - y);
                if (distance < nearestDistance) {
                    nearestDistance = distance;
                    nearest = robots.customdata[i];
                }
            }
            if (nearest !== null) {
                customdata = nearest;
            }
        }
        window.dash_clientside.set_props(storeId, {
            data: { token: Date.now(), customdata: customdata },
        });
    },
    true
);

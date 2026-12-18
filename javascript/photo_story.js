/* A1111 loads extension scripts at startup. Only poll while a render is pending. */
(() => {
    let running = false;
    let finished = false;
    window.photoStoryDone = () => { finished = true; clear(); };
    const url = new URL(location.pathname.replace(/\/?$/, "/") + "comic-story-progress", location.origin);
    const el = id => gradioApp().querySelector("#" + id);
    function display(target, message, value) {
        const node = el(target);
        if (!node) return;
        const bar = document.createElement("progress");
        bar.max = 100;
        if (value !== null) bar.value = value;
        bar.style.cssText = "width:100%;height:12px;accent-color:#e87923";
        node.replaceChildren(document.createTextNode(message), bar);
    }
    function clear() {
        for (let i=0; i<=4; i++) el("ps_meter_"+i)?.replaceChildren();
    }
    document.addEventListener("click", async event => {
        const button = event.composedPath().find(n => n.id?.startsWith("ps_render_"));
        if (!button || running) return;
        running = true;
        finished = false;
        const start = Date.now();
        let completed = 0;
        let lastActive = start;
        display("ps_meter_0", "Warte auf A1111 ...", null);
        try {
            while (true) {
                await new Promise(resolve => setTimeout(resolve, 450));
                if (finished) break;
                const response = await fetch(url, {cache:"no-store"});
                if (!response.ok) break;
                const p = await response.json();
                if (finished) break;
                if (!p.count) {
                    if (Date.now()-lastActive > 30000) break;
                    continue;
                }
                lastActive = Date.now();
                // When job n starts, all previous PNGs are completely written.
                // The normal callback supplies the last image, also for single jobs.
                if (p.n - 1 > completed) {
                    const trigger = el("ps_refresh_ready");
                    const button = trigger?.matches("button") ? trigger : trigger?.querySelector("button");
                    if (button) {
                        completed = p.n - 1;
                        button.click();
                    }
                }
                clear();
                const percent = p.steps ? Math.floor(100*p.step/p.steps) : null;
                const step = p.step ? "Schritt "+p.step+"/"+p.steps+" · "+percent+" %" : "Vorbereitung";
                const label = "Seite "+p.page+" · Panel "+p.panel+" · "+step+" · "+p.seconds+" s";
                display("ps_meter_0", "Bild "+p.n+"/"+p.count+" · "+label, p.step ? percent : null);
                const page = el("ps_page")?.querySelector("textarea,input")?.value;
                if (Number.parseInt(page,10) === p.page) display("ps_meter_"+p.panel, label, p.step ? percent : null);
            }
        } finally {
            clear();
            running = false;
        }
    }, true);
})();

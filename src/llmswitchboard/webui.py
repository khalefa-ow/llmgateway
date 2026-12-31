"""The trace search page served by the gateway at ``/traces`` (static shell; data needs the gateway key unless
the browser is on the same machine)."""

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>llmswitchboard traces</title>
<style>
body{font:14px system-ui;margin:0;display:flex;flex-direction:column;height:100vh}
form{display:flex;flex-wrap:wrap;gap:.5em;padding:.7em 1em;background:#f1f3f4;border-bottom:1px solid #ccc;align-items:end}
label{display:flex;flex-direction:column;font-size:12px;color:#555}
input,select,button{font:inherit;padding:.35em .5em}input[name=q]{width:20em}input[type=number]{width:6em}
button{background:#1a73e8;color:#fff;border:0;border-radius:4px;padding:.45em 1.1em;cursor:pointer}
#status{margin-left:auto;color:#555}iframe{flex:1;border:0;width:100%}
</style>
<form id="f">
<label>Project<input name="project" id="project" list="projects" size="12" placeholder="all projects"></label>
<datalist id="projects"></datalist>
<label>Search words<input name="q" placeholder="prompt, response, model" autofocus></label>
<label>Profile<input name="profile" id="profile" list="profiles" size="12" placeholder="all profiles"></label>
<datalist id="profiles"></datalist>
<label>Model<input name="model" size="12"></label>
<label>Incoming port<input name="incoming_port" size="7" inputmode="numeric"></label>
<label>Source port<input name="source_port" size="7" inputmode="numeric"></label>
<label>Status<select name="status"><option value="">any</option><option>succeeded</option><option>failed</option></select></label>
<label>Since<input name="since" size="6" placeholder="2h, 7d"></label>
<label>Min cost $<input name="min_cost" type="number" step="any" min="0"></label>
<label>Limit<input name="limit" type="number" value="20" min="1"></label>
<button>Search</button>
<details id="settings"><summary style="cursor:pointer">Settings</summary>
<label>Gateway key<input id="key" type="password" size="14" autocomplete="off"></label>
</details><span id="status" role="status"></span>
</form>
<iframe id="out" title="results"></iframe>
<script>
const f = document.getElementById("f"), key = document.getElementById("key"), out = document.getElementById("out"),
      settings = document.getElementById("settings"), status = document.getElementById("status");
key.value = localStorage.getItem("llmgateway_key") || "";
settings.open = false;
// Fragment links in srcdoc can resolve against the parent /traces URL.
out.addEventListener("load", () => {
  const doc = out.contentDocument;
  doc.addEventListener("click", event => {
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    event.preventDefault();
    doc.getElementById(link.hash.slice(1))?.scrollIntoView();
  });
});
// Suggest the active, default and recently used projects; empty means the one new traces go to.
async function loadProjects() {
  const token = key.value.trim();
  try {
    const r = await fetch("/v1/admin/project", token ? {headers: {Authorization: "Bearer " + token}} : {});
    if (!r.ok) return;
    const p = await r.json(), list = document.getElementById("projects");
    document.getElementById("project").placeholder = "all projects";
    list.replaceChildren(...[...new Set([p.project, p.default, ...(p.recent || [])].filter(Boolean))]
      .map(name => Object.assign(document.createElement("option"), {value: name})));
    document.getElementById("profiles").replaceChildren(...(p.profiles || [])
      .map(name => Object.assign(document.createElement("option"), {value: name})));
  } catch (err) {}
}
f.addEventListener("submit", async (e) => {
  e.preventDefault();
  const token = key.value.trim();  // not needed from this machine; asked for only after a 401
  const params = new URLSearchParams({format: "html"});
  for (const [k, v] of new FormData(f)) if (v) params.set(k, v);
  status.textContent = "searching...";
  try {
    const r = await fetch("/v1/admin/traces?" + params, token ? {headers: {Authorization: "Bearer " + token}} : {});
    const text = await r.text();
    if (r.status === 401) { settings.open = true; key.select(); }
    if (!r.ok) { status.textContent = r.status === 401 ? (token ? "wrong gateway key" : "enter the gateway key") : "error " + r.status; out.srcdoc = ""; return; }
    if (token) localStorage.setItem("llmgateway_key", token);
    settings.open = false;
    out.srcdoc = text;
    const shown = (text.match(/data-project="([^"]*)"/) || [])[1];
    status.textContent = shown ? "project " + shown : "done";
    loadProjects();
  } catch (err) { status.textContent = "could not reach the gateway"; }
});
f.requestSubmit();
</script>
"""

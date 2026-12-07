// Vanilla JS, no build step, no CDN. Talks only to the local FastAPI server.
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  chips: [], // {code, status, title}
  saved: false,
};

function setStatus(message, isError = false) {
  const el = $("status");
  el.textContent = message;
  el.className = "status" + (isError ? " error" : "");
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch (_) {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return response.json();
}

/* ---------- profile ---------- */

function renderChips() {
  const holder = $("chips");
  holder.textContent = "";
  for (const chip of state.chips) {
    const el = document.createElement("span");
    el.className = "chip";
    const label = document.createElement("span");
    label.textContent = `${chip.code} `;
    const stateEl = document.createElement("span");
    stateEl.className = "state";
    stateEl.textContent = chip.status.replace("_", " ");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `remove ${chip.code}`);
    remove.addEventListener("click", () => {
      state.chips = state.chips.filter((c) => c.code !== chip.code);
      renderChips();
    });
    el.append(label, stateEl, remove);
    holder.append(el);
  }
}

async function loadPrograms() {
  const programs = await api("/api/programs");
  const select = $("program");
  for (const program of programs) {
    const option = document.createElement("option");
    option.value = program.code;
    option.textContent = program.name || program.code;
    select.append(option);
  }
}

async function loadProfile() {
  let profile;
  try {
    profile = await api("/api/profile");
  } catch (_) {
    return; // nothing saved yet; keep the form defaults
  }
  state.chips = (profile.entries || []).map((entry) => ({
    code: entry.code,
    status: entry.status,
  }));
  $("interests").value = profile.interests || "";
  $("credits-min").value = profile.credits_min;
  $("credits-max").value = profile.credits_max;
  $("target-term").value = profile.target_term;
  $("allow-summer").checked = Boolean(profile.allow_summer);
  $("allow-winter").checked = Boolean(profile.allow_winter);
  if (profile.program) $("program").value = profile.program;
  renderChips();
  state.saved = true;
  await loadRequirements();
}

function collectProfile() {
  return {
    entries: state.chips.map(({ code, status }) => ({ code, status })),
    interests: $("interests").value,
    credits_min: Number($("credits-min").value),
    credits_max: Number($("credits-max").value),
    target_term: $("target-term").value.trim(),
    allow_summer: $("allow-summer").checked,
    allow_winter: $("allow-winter").checked,
    program: $("program").value || null,
  };
}

async function addChip(code, status) {
  const course = await api(`/api/courses/${encodeURIComponent(code)}`);
  if (state.chips.some((chip) => chip.code === course.code)) {
    setStatus(`${course.code} is already on the profile.`, true);
    return;
  }
  state.chips.push({ code: course.code, status });
  renderChips();
  setStatus(`Added ${course.code} (${course.title}).`);
}

/* ---------- next semester ---------- */

function renderRecommendation(rec) {
  const holder = $("next-output");
  holder.textContent = "";
  if (!rec.picks.length) {
    holder.append(text("p", "No eligible courses came back. Check prereqs and the target term."));
  }
  for (const pick of rec.picks) {
    const el = document.createElement("div");
    el.className = "pick";
    el.append(
      text("div", `${pick.code} — ${pick.title}`, "title"),
      text(
        "div",
        `${pick.credits_min}–${pick.credits_max} credits · ${pick.reason}`,
        "meta"
      )
    );
    if (pick.requirement_section) {
      el.append(text("div", `Requirement: ${pick.requirement_section}`, "meta"));
    }
    if (pick.offering_pattern) {
      el.append(text("div", `Offered: ${pick.offering_pattern}`, "meta"));
    }
    if (pick.later) {
      el.append(text("div", "Not offered in the target term — kept for planning.", "meta"));
    }
    for (const note of pick.prereq_notes) {
      el.append(text("div", `Note: ${note}`, "notes"));
    }
    holder.append(el);
  }
  for (const note of rec.notes) {
    holder.append(text("div", note, "notes"));
  }
  const total = document.createElement("div");
  total.className = "total";
  total.textContent = `Total: ${rec.total_credits_min}–${rec.total_credits_max} credits`;
  holder.append(total);
}

function text(tag, content, className) {
  const el = document.createElement(tag);
  el.textContent = content;
  if (className) el.className = className;
  return el;
}

/* ---------- plan to graduation ---------- */

function renderPlan(plan) {
  const holder = $("plan-output");
  holder.textContent = "";
  const projections = document.createElement("div");
  projections.className = "projections";
  const arithmetic = text("strong", plan.arithmetic);
  projections.append(
    text("span", "Best case (arithmetic): "),
    arithmetic,
    text("span", " · graph-constrained: ")
  );
  projections.append(text("strong", plan.graph_constrained));
  if (plan.arithmetic !== plan.graph_constrained) {
    projections.append(
      text("span", " — the projections disagree; the graph-constrained term is the reportable one.")
    );
  }
  if (plan.assumed_hours_floor) {
    projections.append(
      text("span", ` · no program selected: assuming the ${plan.required_hours}-hour floor.`)
    );
  }
  holder.append(projections);

  const columns = document.createElement("div");
  columns.className = "semesters";
  for (const semester of plan.semesters) {
    const col = document.createElement("div");
    col.className = "semester";
    const heading = document.createElement("h4");
    heading.textContent = semester.term;
    col.append(heading);
    if (semester.picks.length) {
      const list = document.createElement("ul");
      for (const pick of semester.picks) {
        list.append(text("li", `${pick.code} (${pick.credits_min} cr)`));
      }
      col.append(list);
    } else {
      col.append(text("div", "—", "meta"));
    }
    col.append(
      text(
        "div",
        `${semester.total_credits_min} cr · ${semester.upper_div_hours} upper-division`,
        "totals"
      ),
      text("div", "tentative", "tentative")
    );
    columns.append(col);
  }
  holder.append(columns);
  if (plan.override) {
    holder.append(
      text(
        "div",
        `Graduation date ${plan.override.term} is a student-supplied override, not a computation.`,
        "hint"
      )
    );
  }
}

/* ---------- requirements ---------- */

async function loadRequirements() {
  const program = $("program").value;
  const holder = $("requirements-output");
  holder.textContent = "";
  if (!program) {
    holder.append(text("p", "Pick a degree program to see section gaps.", "hint"));
    return;
  }
  let sections;
  try {
    sections = await api(
      `/api/requirements?program=${encodeURIComponent(program)}&evaluate=1`
    );
  } catch (error) {
    holder.append(text("p", String(error.message), "notes"));
    return;
  }
  for (const section of sections) {
    const el = document.createElement("div");
    el.className = "req";
    const heading = document.createElement("div");
    heading.append(text("strong", section.name || "(unnamed)"));
    const badge = document.createElement("span");
    badge.className = `badge ${section.state}`;
    badge.textContent = section.state.replace("_", " ");
    heading.append(badge);
    el.append(heading);
    if (section.kind === "prose") {
      el.append(text("div", section.rule || section.comment || "", "meta"));
      el.append(text("div", "Listed for your advisor; prose rules are never evaluated.", "hint"));
    } else {
      if (section.missing && section.missing.length) {
        el.append(text("div", `Missing: ${section.missing.join(", ")}`, "meta"));
      }
      if (section.met && section.met.length) {
        el.append(text("div", `Met: ${section.met.join(", ")}`, "meta"));
      }
      el.append(text("div", "Advisory only — gaps are surfaced, completion is never declared.", "hint"));
    }
    holder.append(el);
  }
}

/* ---------- wiring ---------- */

$("chip-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await addChip($("chip-code").value.trim().toUpperCase(), $("chip-status").value);
    $("chip-code").value = "";
  } catch (error) {
    setStatus(String(error.message), true);
  }
});

$("save-profile").addEventListener("click", async () => {
  try {
    await api("/api/profile", { method: "POST", body: JSON.stringify(collectProfile()) });
    state.saved = true;
    setStatus("Profile saved.");
    await loadRequirements();
  } catch (error) {
    setStatus(String(error.message), true);
  }
});

$("recommend").addEventListener("click", async () => {
  try {
    if (!state.saved) {
      await api("/api/profile", { method: "POST", body: JSON.stringify(collectProfile()) });
      state.saved = true;
    }
    renderRecommendation(await api("/api/recommend", { method: "POST", body: "{}" }));
    setStatus("Recommended.");
  } catch (error) {
    setStatus(String(error.message), true);
  }
});

$("plan").addEventListener("click", async () => {
  try {
    if (!state.saved) {
      await api("/api/profile", { method: "POST", body: JSON.stringify(collectProfile()) });
      state.saved = true;
    }
    renderPlan(await api("/api/plan", { method: "POST", body: "{}" }));
    setStatus("Plan rendered (tentative).");
  } catch (error) {
    setStatus(String(error.message), true);
  }
});

$("program").addEventListener("change", loadRequirements);

loadPrograms().then(loadProfile).catch((error) => setStatus(String(error.message), true));
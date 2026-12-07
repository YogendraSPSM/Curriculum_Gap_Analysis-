/**
 * Curriculum Gap Analysis — Production Frontend (Vanilla JS)
 * Connects strictly to existing FastAPI endpoints over same-origin HTTP.
 */

(() => {
  "use strict";

  const API_BASE = "";

  const state = {
    isBusy: false,
    courseMode: "pdf",       // "pdf" | "docx" | "text"
    standardsMode: "pdf",    // "pdf" | "docx" | "text"
    courseUploaded: null,    // CourseUploadResponse
    courseIndexedMeta: null, // { mode, courseId, text }
    standardsUploaded: null, // StandardsUploadResponse
    standardsParsedMeta: null, // { mode, text }
    standardMetaById: {},    // Optional lookup from uploaded standards for source/page provenance
    currentAnalysis: null,   // AnalysisResultResponse
  };

  // DOM References
  const el = {
    healthPill: document.getElementById("health-pill"),
    globalAlert: document.getElementById("global-alert"),
    stepperItems: document.querySelectorAll(".step-item"),

    courseIdInput: document.getElementById("course-id-input"),
    recentSelect: document.getElementById("recent-analyses-select"),
    refreshAnalysesBtn: document.getElementById("refresh-analyses-btn"),

    modeButtons: document.querySelectorAll(".mode-btn"),

    courseFilePanel: document.getElementById("course-file-panel"),
    courseTextPanel: document.getElementById("course-text-panel"),
    courseUploadHelp: document.getElementById("course-upload-help"),
    courseFileDropTitle: document.getElementById("course-file-drop-title"),
    courseFileInput: document.getElementById("course-file-input"),
    courseFileName: document.getElementById("course-file-name"),
    courseTextInput: document.getElementById("course-text-input"),
    uploadCourseBtn: document.getElementById("upload-course-btn"),
    courseUploadBadge: document.getElementById("course-upload-badge"),
    courseUploadFeedback: document.getElementById("course-upload-feedback"),

    standardsFilePanel: document.getElementById("standards-file-panel"),
    standardsTextPanel: document.getElementById("standards-text-panel"),
    standardsUploadHelp: document.getElementById("standards-upload-help"),
    standardsFileDropTitle: document.getElementById("standards-file-drop-title"),
    standardsFileInput: document.getElementById("standards-file-input"),
    standardsFileName: document.getElementById("standards-file-name"),
    standardsTextInput: document.getElementById("standards-text-input"),
    uploadStandardsBtn: document.getElementById("upload-standards-btn"),
    standardsUploadBadge: document.getElementById("standards-upload-badge"),
    standardsUploadFeedback: document.getElementById("standards-upload-feedback"),

    runReadinessText: document.getElementById("run-readiness-text"),
    resetBtn: document.getElementById("reset-btn"),
    runAnalysisBtn: document.getElementById("run-analysis-btn"),
    loadingPanel: document.getElementById("loading-panel"),
    loadingTitle: document.getElementById("loading-title"),
    loadingSubtitle: document.getElementById("loading-subtitle"),

    failurePanel: document.getElementById("execution-failure-panel"),
    failureAnalysisId: document.getElementById("failure-analysis-id"),
    failureMessage: document.getElementById("failure-message"),

    resultsSection: document.getElementById("results-section"),
    resultCourseId: document.getElementById("result-course-id"),
    resultAnalysisId: document.getElementById("result-analysis-id"),
    resultModelUsed: document.getElementById("result-model-used"),
    resultGeneratedAt: document.getElementById("result-generated-at"),
    resultExecBadge: document.getElementById("result-exec-badge"),
    incompleteBanner: document.getElementById("incomplete-banner"),

    downloadJsonBtn: document.getElementById("download-json-btn"),
    downloadCsvBtn: document.getElementById("download-csv-btn"),

    kpiCoveragePct: document.getElementById("kpi-coverage-pct"),
    kpiTotal: document.getElementById("kpi-total"),
    kpiEvaluatedSub: document.getElementById("kpi-evaluated-sub"),
    kpiCovered: document.getElementById("kpi-covered"),
    kpiPartial: document.getElementById("kpi-partial"),
    kpiGap: document.getElementById("kpi-gap"),
    kpiNoEvidence: document.getElementById("kpi-no-evidence"),
    kpiFailedCard: document.getElementById("kpi-failed-card"),
    kpiFailed: document.getElementById("kpi-failed"),

    tabButtons: document.querySelectorAll(".tab-btn"),
    tabPanels: document.querySelectorAll(".tab-panel"),
    tabCountMatrix: document.getElementById("tab-count-matrix"),
    tabCountGaps: document.getElementById("tab-count-gaps"),
    tabCountRecs: document.getElementById("tab-count-recs"),
    tabCountEvidence: document.getElementById("tab-count-evidence"),

    matrixStatusFilter: document.getElementById("matrix-status-filter"),
    matrixSearchInput: document.getElementById("matrix-search-input"),
    matrixFilterSummary: document.getElementById("matrix-filter-summary"),
    coverageMatrixList: document.getElementById("coverage-matrix-list"),

    gapsPriorityFilter: document.getElementById("gaps-priority-filter"),
    gapsFilterSummary: document.getElementById("gaps-filter-summary"),
    prioritizedGapsList: document.getElementById("prioritized-gaps-list"),

    recommendationsList: document.getElementById("recommendations-list"),

    evidenceSummaryBar: document.getElementById("evidence-summary-bar"),
    evidenceTableBody: document.getElementById("evidence-table-body"),
  };

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showGlobalAlert(message, type = "error") {
    el.globalAlert.textContent = message;
    el.globalAlert.className = `alert alert-${type}`;
  }

  function clearGlobalAlert() {
    el.globalAlert.textContent = "";
    el.globalAlert.className = "alert hidden";
  }

  function setFeedback(container, message, kind) {
    container.textContent = message;
    container.className = `inline-feedback ${kind}`;
  }

  function clearFeedback(container) {
    container.textContent = "";
    container.className = "inline-feedback hidden";
  }

  function setActiveStep(activeStep) {
    el.stepperItems.forEach((item) => {
      const stepNum = Number(item.dataset.step);
      item.classList.remove("active", "completed");
      if (stepNum < activeStep) {
        item.classList.add("completed");
      } else if (stepNum === activeStep) {
        item.classList.add("active");
      }
    });
  }

  function setBusy(busy, title = "", subtitle = "") {
    state.isBusy = busy;
    el.runAnalysisBtn.disabled = busy;
    el.uploadCourseBtn.disabled = busy;
    el.uploadStandardsBtn.disabled = busy;
    el.resetBtn.disabled = busy;
    el.recentSelect.disabled = busy;
    el.refreshAnalysesBtn.disabled = busy;
    el.modeButtons.forEach((btn) => {
      btn.disabled = busy;
    });

    if (busy) {
      el.loadingTitle.textContent = title || "Processing…";
      el.loadingSubtitle.textContent = subtitle || "Please wait while the backend completes this step.";
      el.loadingPanel.classList.remove("hidden");
    } else {
      el.loadingPanel.classList.add("hidden");
    }
  }

  async function parseApiResponse(response) {
    const contentType = (response.headers.get("content-type") || "").toLowerCase();
    let payload = null;
    if (contentType.includes("application/json")) {
      try {
        payload = await response.json();
      } catch (_err) {
        throw new Error(`Invalid JSON response from server (HTTP ${response.status}).`);
      }
    } else {
      const text = await response.text();
      if (!response.ok) {
        throw new Error(text || `Request failed with HTTP ${response.status}.`);
      }
      throw new Error("Unexpected non-JSON response received from API.");
    }

    if (!response.ok) {
      const detail = (payload && (payload.detail || payload.message || payload.error)) || `HTTP ${response.status}`;
      const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      error.status = response.status;
      error.payload = payload;
      throw error;
    }

    return payload;
  }

  async function checkHealth() {
    try {
      const resp = await fetch(`${API_BASE}/health`);
      const data = await parseApiResponse(resp);
      if (data.status === "ok") {
        el.healthPill.className = "health-pill health-ok";
        el.healthPill.textContent = `Connected • ${data.active_provider || "ready"} • ${data.chroma_collection || "chroma"}`;
      } else {
        el.healthPill.className = "health-pill health-error";
        el.healthPill.textContent = `Degraded • ${data.error || "Check backend config"}`;
      }
    } catch (err) {
      el.healthPill.className = "health-pill health-error";
      el.healthPill.textContent = `Backend unavailable (${err.message})`;
    }
  }

  async function loadRecentAnalyses() {
    try {
      const resp = await fetch(`${API_BASE}/api/v1/analyses`);
      const data = await parseApiResponse(resp);
      const existingVal = el.recentSelect.value;
      el.recentSelect.innerHTML = '<option value="">Select a saved analysis…</option>';
      (data.analyses || []).forEach((item) => {
        const opt = document.createElement("option");
        opt.value = item.analysis_id;
        const pct = typeof item.coverage_percentage === "number" ? `${item.coverage_percentage.toFixed(1)}%` : "—";
        opt.textContent = `${item.course_id} • ${item.execution_status} (${pct}) — ${item.analysis_id}`;
        el.recentSelect.appendChild(opt);
      });
      if (existingVal) {
        el.recentSelect.value = existingVal;
      }
    } catch (_err) {
      // Non-fatal: history dropdown stays at default option
    }
  }

  function validateSelectedFile(fileInput, label, expectedMode) {
    const file = fileInput.files && fileInput.files[0];
    const expectedExt = expectedMode === "docx" ? ".docx" : ".pdf";
    const expectedLabel = expectedMode === "docx" ? "Word (.docx)" : "PDF (.pdf)";
    if (!file) {
      throw new Error(`Please choose a ${label} ${expectedLabel} file first.`);
    }
    if (!file.name.toLowerCase().endsWith(expectedExt)) {
      throw new Error(`Unsupported file '${file.name}'. Please select a ${expectedLabel} file.`);
    }
    if (file.size === 0) {
      throw new Error(`Selected file '${file.name}' is empty (0 bytes).`);
    }
    return file;
  }

  function clearCoursePreparedState() {
    state.courseUploaded = null;
    state.courseIndexedMeta = null;
    el.courseUploadBadge.classList.add("hidden");
    clearFeedback(el.courseUploadFeedback);
  }

  function clearStandardsPreparedState() {
    state.standardsUploaded = null;
    state.standardsParsedMeta = null;
    state.standardMetaById = {};
    el.standardsUploadBadge.classList.add("hidden");
    clearFeedback(el.standardsUploadFeedback);
  }

  function setInputMode(target, mode) {
    if (state.isBusy) return;
    const isCourse = target === "course";
    if (isCourse) {
      state.courseMode = mode;
      clearCoursePreparedState();
      el.courseFileInput.value = "";
      el.courseFileName.textContent = "No file selected";
      const isText = mode === "text";
      el.courseFilePanel.classList.toggle("hidden", isText);
      el.courseTextPanel.classList.toggle("hidden", !isText);
      if (mode === "docx") {
        el.courseFileInput.accept = ".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
        el.courseUploadHelp.textContent = "Upload a course syllabus, lesson guide, or curriculum unit Word (.docx) file.";
        el.courseFileDropTitle.textContent = "Choose Course Word (.docx)";
        el.uploadCourseBtn.textContent = "Upload Course Word (.docx)";
      } else if (mode === "text") {
        el.uploadCourseBtn.textContent = "Index Course Text";
      } else {
        el.courseFileInput.accept = ".pdf,application/pdf";
        el.courseUploadHelp.textContent = "Upload a course syllabus, lesson guide, or curriculum unit PDF.";
        el.courseFileDropTitle.textContent = "Choose Course PDF";
        el.uploadCourseBtn.textContent = "Upload Course PDF";
      }
    } else {
      state.standardsMode = mode;
      clearStandardsPreparedState();
      el.standardsFileInput.value = "";
      el.standardsFileName.textContent = "No file selected";
      const isText = mode === "text";
      el.standardsFilePanel.classList.toggle("hidden", isText);
      el.standardsTextPanel.classList.toggle("hidden", !isText);
      if (mode === "docx") {
        el.standardsFileInput.accept = ".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
        el.standardsUploadHelp.textContent = "Upload the target educational standards framework Word (.docx) file.";
        el.standardsFileDropTitle.textContent = "Choose Standards Word (.docx)";
        el.uploadStandardsBtn.textContent = "Upload Standards Word (.docx)";
      } else if (mode === "text") {
        el.uploadStandardsBtn.textContent = "Parse Standards Text";
      } else {
        el.standardsFileInput.accept = ".pdf,application/pdf";
        el.standardsUploadHelp.textContent = "Upload the target educational standards framework PDF.";
        el.standardsFileDropTitle.textContent = "Choose Standards PDF";
        el.uploadStandardsBtn.textContent = "Upload Standards PDF";
      }
    }

    el.modeButtons.forEach((btn) => {
      if (btn.dataset.target === target) {
        const active = btn.dataset.mode === mode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      }
    });
    updateReadinessSummary();
  }

  function isCoursePreparedForCurrentInput(courseId) {
    if (!state.courseUploaded || !state.courseIndexedMeta) return false;
    if (state.courseIndexedMeta.mode !== state.courseMode) return false;
    if (state.courseIndexedMeta.courseId !== courseId) return false;
    if (state.courseMode === "text") {
      return state.courseIndexedMeta.text === el.courseTextInput.value.trim();
    }
    return true;
  }

  function isStandardsPreparedForCurrentInput() {
    if (!state.standardsUploaded || !state.standardsParsedMeta) return false;
    if (state.standardsParsedMeta.mode !== state.standardsMode) return false;
    if (state.standardsMode === "text") {
      return state.standardsParsedMeta.text === el.standardsTextInput.value.trim();
    }
    return true;
  }

  async function submitCourseInput() {
    clearGlobalAlert();
    clearFeedback(el.courseUploadFeedback);
    const courseId = el.courseIdInput.value.trim();
    if (!courseId) {
      const msg = "Please enter a Course ID before indexing course content.";
      setFeedback(el.courseUploadFeedback, msg, "error");
      el.courseIdInput.focus();
      throw new Error(msg);
    }

    if (state.courseMode === "text") {
      const rawText = el.courseTextInput.value.trim();
      if (!rawText) {
        const msg = "Pasted course text cannot be empty.";
        setFeedback(el.courseUploadFeedback, msg, "error");
        el.courseTextInput.focus();
        throw new Error(msg);
      }

      setBusy(true, "Indexing pasted course text…", `Chunking and embedding text for ${courseId}.`);
      try {
        const resp = await fetch(`${API_BASE}/api/v1/courses/text`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ course_id: courseId, text: rawText }),
        });
        const data = await parseApiResponse(resp);
        state.courseUploaded = data;
        state.courseIndexedMeta = { mode: "text", courseId: data.course_id, text: rawText };
        el.courseUploadBadge.textContent =
          data.status === "skipped" ? "Already Indexed" : `v${data.document_version || 1} • ${data.chunks_indexed} chunks`;
        el.courseUploadBadge.classList.remove("hidden");

        const msg =
          data.status === "skipped"
            ? `Course '${data.course_id}' already has this pasted content indexed (${data.reason || "duplicate"}).`
            : `Indexed pasted course text for '${data.course_id}' (${data.chunks_indexed} chunks, version ${data.document_version || 1}).`;
        setFeedback(el.courseUploadFeedback, msg, "success");
        updateReadinessSummary();
        return data;
      } catch (err) {
        clearCoursePreparedState();
        setFeedback(el.courseUploadFeedback, err.message, "error");
        throw err;
      } finally {
        setBusy(false);
      }
    }

    const file = validateSelectedFile(el.courseFileInput, "course content", state.courseMode);
    const formData = new FormData();
    formData.append("course_id", courseId);
    formData.append("file", file);

    setBusy(true, "Uploading & indexing course document…", `Processing ${file.name} for ${courseId}.`);
    try {
      const resp = await fetch(`${API_BASE}/api/v1/courses/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await parseApiResponse(resp);
      state.courseUploaded = data;
      state.courseIndexedMeta = { mode: state.courseMode, courseId: data.course_id };
      el.courseUploadBadge.textContent =
        data.status === "skipped" ? "Already Indexed" : `v${data.document_version || 1} • ${data.chunks_indexed} chunks`;
      el.courseUploadBadge.classList.remove("hidden");

      const msg =
        data.status === "skipped"
          ? `Course '${data.course_id}' already has '${data.filename || file.name}' indexed (${data.reason || "duplicate"}).`
          : `Indexed '${data.filename || file.name}' for '${data.course_id}' (${data.chunks_indexed} chunks, version ${data.document_version || 1}).`;
      setFeedback(el.courseUploadFeedback, msg, "success");
      updateReadinessSummary();
      return data;
    } catch (err) {
      clearCoursePreparedState();
      setFeedback(el.courseUploadFeedback, err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function submitStandardsInput() {
    clearGlobalAlert();
    clearFeedback(el.standardsUploadFeedback);

    if (state.standardsMode === "text") {
      const rawText = el.standardsTextInput.value.trim();
      if (!rawText) {
        const msg = "Pasted standards text cannot be empty.";
        setFeedback(el.standardsUploadFeedback, msg, "error");
        el.standardsTextInput.focus();
        throw new Error(msg);
      }

      setBusy(true, "Parsing pasted standards text…", "Extracting structured educational standards.");
      try {
        const resp = await fetch(`${API_BASE}/api/v1/standards/text`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: rawText }),
        });
        const data = await parseApiResponse(resp);
        state.standardsUploaded = data;
        state.standardsParsedMeta = { mode: "text", text: rawText };
        state.standardMetaById = {};
        (data.standards || []).forEach((s) => {
          if (s.standard_id) state.standardMetaById[s.standard_id] = s;
          if (s.record_id) state.standardMetaById[s.record_id] = s;
        });

        el.standardsUploadBadge.textContent = `${data.total_parsed} standards`;
        el.standardsUploadBadge.classList.remove("hidden");
        setFeedback(
          el.standardsUploadFeedback,
          `Parsed ${data.total_parsed} standards from pasted text.`,
          "success"
        );
        updateReadinessSummary();
        return data;
      } catch (err) {
        clearStandardsPreparedState();
        setFeedback(el.standardsUploadFeedback, err.message, "error");
        throw err;
      } finally {
        setBusy(false);
      }
    }

    const file = validateSelectedFile(el.standardsFileInput, "target standards", state.standardsMode);
    const formData = new FormData();
    formData.append("file", file);

    setBusy(true, "Uploading & parsing standards document…", `Extracting standards from ${file.name}.`);
    try {
      const resp = await fetch(`${API_BASE}/api/v1/standards/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await parseApiResponse(resp);
      state.standardsUploaded = data;
      state.standardsParsedMeta = { mode: state.standardsMode };
      state.standardMetaById = {};
      (data.standards || []).forEach((s) => {
        if (s.standard_id) state.standardMetaById[s.standard_id] = s;
        if (s.record_id) state.standardMetaById[s.record_id] = s;
      });

      el.standardsUploadBadge.textContent = `${data.total_parsed} standards`;
      el.standardsUploadBadge.classList.remove("hidden");
      setFeedback(
        el.standardsUploadFeedback,
        `Parsed ${data.total_parsed} standards from '${data.source_document}'.`,
        "success"
      );
      updateReadinessSummary();
      return data;
    } catch (err) {
      clearStandardsPreparedState();
      setFeedback(el.standardsUploadFeedback, err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  function updateReadinessSummary() {
    const courseId = el.courseIdInput.value.trim();
    const courseReady = Boolean(courseId && isCoursePreparedForCurrentInput(courseId));
    const stdReady = isStandardsPreparedForCurrentInput();

    if (courseReady && stdReady) {
      el.runReadinessText.textContent = `Ready to analyze '${state.courseUploaded.course_id}' against ${state.standardsUploaded.total_parsed} parsed standards.`;
      setActiveStep(2);
    } else if (courseReady || stdReady) {
      el.runReadinessText.textContent = "Complete both Course Content (Input A) and Target Standards (Input B) before running analysis.";
      setActiveStep(1);
    } else {
      el.runReadinessText.textContent = "Provide both Course Content and Target Standards (PDF, Word .docx, or pasted text) and enter a Course ID to run gap analysis.";
      setActiveStep(1);
    }
  }

  async function handleRunAnalysis() {
    if (state.isBusy) return;
    clearGlobalAlert();
    el.failurePanel.classList.add("hidden");

    const courseId = el.courseIdInput.value.trim();
    if (!courseId) {
      showGlobalAlert("Please enter a Course ID before running analysis.", "error");
      el.courseIdInput.focus();
      return;
    }

    try {
      if (!isCoursePreparedForCurrentInput(courseId)) {
        await submitCourseInput();
      }
      if (!isStandardsPreparedForCurrentInput()) {
        await submitStandardsInput();
      }

      if (!isCoursePreparedForCurrentInput(courseId) || !isStandardsPreparedForCurrentInput()) {
        showGlobalAlert("Please provide both Course Content (Input A) and Target Standards (Input B) first.", "error");
        return;
      }

      setActiveStep(2);
      setBusy(
        true,
        "Running curriculum gap analysis…",
        `Evaluating '${state.courseUploaded.course_id || courseId}' against ${state.standardsUploaded.total_parsed} target standards.`
      );

      const resp = await fetch(`${API_BASE}/api/v1/analyses`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ course_id: state.courseUploaded.course_id || courseId }),
      });
      const result = await parseApiResponse(resp);
      renderAnalysisResult(result);
      await loadRecentAnalyses();
    } catch (err) {
      if (err.payload && err.payload.execution_status === "FAILED") {
        renderExecutionFailure(
          err.payload.analysis_id || "",
          err.payload.detail || err.message
        );
      } else {
        showGlobalAlert(`Analysis failed: ${err.message}`, "error");
      }
    } finally {
      setBusy(false);
    }
  }

  async function fetchAnalysisById(analysisId) {
    if (!analysisId || state.isBusy) return;
    clearGlobalAlert();
    setBusy(true, "Loading analysis result…", `Fetching run ${analysisId}.`);
    try {
      const resp = await fetch(`${API_BASE}/api/v1/analyses/${encodeURIComponent(analysisId)}`);
      const result = await parseApiResponse(resp);
      renderAnalysisResult(result);
    } catch (err) {
      showGlobalAlert(`Could not load analysis '${analysisId}': ${err.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  function renderExecutionFailure(analysisId, message) {
    el.resultsSection.classList.add("hidden");
    el.failureAnalysisId.textContent = analysisId ? `Run ID: ${analysisId}` : "";
    el.failureMessage.textContent = message || "An unexpected backend error interrupted the analysis.";
    el.failurePanel.classList.remove("hidden");
    setActiveStep(2);
  }

  function statusBadgeHtml(comp) {
    const isFailed = comp.evaluation_status === "FAILED" || !comp.status;
    if (isFailed) {
      return '<span class="status-badge badge-failed">Failed / Incomplete</span>';
    }
    switch (comp.status) {
      case "Covered":
        return '<span class="status-badge badge-covered">Covered</span>';
      case "Partially Covered":
        return '<span class="status-badge badge-partial">Partially Covered</span>';
      case "Gap":
        return '<span class="status-badge badge-gap">Gap</span>';
      default:
        return `<span class="status-badge badge-no-evidence">${escapeHtml(comp.status)}</span>`;
    }
  }

  function cardStatusClass(comp) {
    if (comp.evaluation_status === "FAILED" || !comp.status) return "status-failed";
    switch (comp.status) {
      case "Covered":
        return "status-covered";
      case "Partially Covered":
        return "status-partial";
      case "Gap":
        return "status-gap";
      default:
        return "status-no-evidence";
    }
  }

  function execBadgeHtml(status) {
    if (status === "COMPLETED") {
      return '<span class="status-badge badge-covered">Completed</span>';
    }
    if (status === "COMPLETED_WITH_FAILURES") {
      return '<span class="status-badge badge-partial">Completed with Failures</span>';
    }
    return '<span class="status-badge badge-failed">Failed</span>';
  }

  function renderAnalysisResult(result) {
    state.currentAnalysis = result;

    if (result.execution_status === "FAILED" && !result.report) {
      renderExecutionFailure(result.analysis_id, result.error_message || "Analysis execution failed.");
      return;
    }

    const report = result.report;
    if (!report) {
      renderExecutionFailure(result.analysis_id, "No report data was returned by the backend.");
      return;
    }

    el.failurePanel.classList.add("hidden");
    el.resultsSection.classList.remove("hidden");
    setActiveStep(4);

    // Header & Metadata
    el.resultCourseId.textContent = report.course_id || result.course_id;
    el.resultAnalysisId.textContent = result.analysis_id;
    el.resultModelUsed.textContent = report.model_used || "—";
    el.resultGeneratedAt.textContent = report.generated_at
      ? new Date(report.generated_at).toLocaleString()
      : "—";
    el.resultExecBadge.innerHTML = execBadgeHtml(result.execution_status);

    // Incomplete Evaluation Banner (strictly separates failed evaluations from curriculum gaps)
    if (result.is_incomplete || report.is_incomplete || (report.failed_count || 0) > 0) {
      el.incompleteBanner.textContent =
        `Incomplete Evaluation: ${report.failed_count} standard(s) failed technical evaluation and are marked ` +
        `"Failed / Incomplete". They are excluded from coverage percentage (${report.coverage_percentage.toFixed(1)}% ` +
        `over ${report.evaluated_count} evaluated standards), Prioritized Gaps, and Recommendations.`;
      el.incompleteBanner.classList.remove("hidden");
    } else {
      el.incompleteBanner.classList.add("hidden");
      el.incompleteBanner.textContent = "";
    }

    // Export Buttons
    if (result.exports && result.exports.json_url && result.exports.csv_url) {
      el.downloadJsonBtn.href = `${API_BASE}${result.exports.json_url}`;
      el.downloadJsonBtn.setAttribute("download", result.exports.json_filename || "report.json");
      el.downloadJsonBtn.classList.remove("disabled");

      el.downloadCsvBtn.href = `${API_BASE}${result.exports.csv_url}`;
      el.downloadCsvBtn.setAttribute("download", result.exports.csv_filename || "report.csv");
      el.downloadCsvBtn.classList.remove("disabled");
    } else {
      el.downloadJsonBtn.href = "#";
      el.downloadJsonBtn.classList.add("disabled");
      el.downloadCsvBtn.href = "#";
      el.downloadCsvBtn.classList.add("disabled");
    }

    // KPI Cards
    el.kpiCoveragePct.textContent = `${Number(report.coverage_percentage || 0).toFixed(1)}%`;
    el.kpiTotal.textContent = String(report.total_standards ?? 0);
    el.kpiEvaluatedSub.textContent = `${report.evaluated_count ?? 0} evaluated`;
    el.kpiCovered.textContent = String(report.covered_count ?? 0);
    el.kpiPartial.textContent = String(report.partially_covered_count ?? 0);
    el.kpiGap.textContent = String(report.gap_count ?? 0);
    el.kpiNoEvidence.textContent = String(report.no_evidence_count ?? 0);

    const failedCnt = Number(report.failed_count ?? 0);
    if (failedCnt > 0) {
      el.kpiFailed.textContent = String(failedCnt);
      el.kpiFailedCard.classList.remove("hidden");
    } else {
      el.kpiFailedCard.classList.add("hidden");
    }

    // Tab counts
    const matrix = report.coverage_matrix || [];
    const gaps = report.prioritized_gaps || [];
    const recs = report.recommendations || [];
    el.tabCountMatrix.textContent = String(matrix.length);
    el.tabCountGaps.textContent = String(gaps.length);
    el.tabCountRecs.textContent = String(recs.length);
    el.tabCountEvidence.textContent = String(matrix.length);

    renderCoverageMatrix();
    renderPrioritizedGaps();
    renderRecommendations(recs);
    renderEvidenceProvenance(matrix);
  }

  function renderCoverageMatrix() {
    const report = state.currentAnalysis && state.currentAnalysis.report;
    if (!report) return;
    const matrix = report.coverage_matrix || [];
    const statusFilter = el.matrixStatusFilter.value;
    const search = el.matrixSearchInput.value.trim().toLowerCase();

    const filtered = matrix.filter((comp) => {
      const isFailed = comp.evaluation_status === "FAILED" || !comp.status;
      if (statusFilter === "FAILED") {
        if (!isFailed) return false;
      } else if (statusFilter !== "ALL") {
        if (isFailed || comp.status !== statusFilter) return false;
      }
      if (search) {
        const hay = `${comp.standard_id || ""} ${comp.title || ""} ${comp.concept || ""} ${comp.explanation || ""}`.toLowerCase();
        if (!hay.includes(search)) return false;
      }
      return true;
    });

    el.matrixFilterSummary.textContent = `Showing ${filtered.length} of ${matrix.length} standards`;

    if (filtered.length === 0) {
      el.coverageMatrixList.innerHTML = '<div class="empty-state">No standards match the selected filter.</div>';
      return;
    }

    el.coverageMatrixList.innerHTML = filtered
      .map((comp) => {
        const titleStr = comp.standard_id || comp.title || comp.concept || comp.record_id;
        const subtitle = comp.title && comp.title !== titleStr ? ` — ${comp.title}` : "";
        const conceptStr = comp.concept || "General Domain";
        const isFailed = comp.evaluation_status === "FAILED" || !comp.status;

        let aspectsHtml = "";
        if (!isFailed) {
          if (comp.supported_aspects && comp.supported_aspects.length > 0) {
            const pills = comp.supported_aspects
              .map((a) => `<span class="pill pill-supported">${escapeHtml(a)}</span>`)
              .join("");
            aspectsHtml += `<div class="item-sub-label">Supported Aspects</div><div class="pill-list">${pills}</div>`;
          }
          if (comp.missing_aspects && comp.missing_aspects.length > 0) {
            const pills = comp.missing_aspects
              .map((a) => `<span class="pill pill-missing">${escapeHtml(a)}</span>`)
              .join("");
            aspectsHtml += `<div class="item-sub-label">Missing Aspects</div><div class="pill-list">${pills}</div>`;
          }
        }

        return `
          <article class="item-card ${cardStatusClass(comp)}">
            <div class="item-card-header">
              <div>
                <div class="item-id">${escapeHtml(titleStr)}${escapeHtml(subtitle)}</div>
                <div class="item-concept">${escapeHtml(conceptStr)}</div>
              </div>
              <div>${statusBadgeHtml(comp)}</div>
            </div>
            <div class="item-body">
              <div><strong>Evaluation Rationale:</strong> ${escapeHtml(comp.explanation || "")}</div>
              ${aspectsHtml}
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderPrioritizedGaps() {
    const report = state.currentAnalysis && state.currentAnalysis.report;
    if (!report) return;
    const gaps = report.prioritized_gaps || [];
    const priorityFilter = el.gapsPriorityFilter.value;

    const filtered = gaps.filter((gap) => {
      if (priorityFilter === "ALL") return true;
      return (gap.priority || "").toLowerCase() === priorityFilter.toLowerCase();
    });

    el.gapsFilterSummary.textContent = `Showing ${filtered.length} of ${gaps.length} prioritized gaps`;

    if (filtered.length === 0) {
      el.prioritizedGapsList.innerHTML =
        gaps.length === 0
          ? '<div class="empty-state">No genuine curriculum gaps identified for evaluated standards.</div>'
          : '<div class="empty-state">No curriculum gaps match the selected priority filter.</div>';
      return;
    }

    el.prioritizedGapsList.innerHTML = filtered
      .map((gap) => {
        const prioLower = (gap.priority || "medium").toLowerCase();
        const prioClass =
          prioLower === "high" ? "priority-high" : prioLower === "low" ? "priority-low" : "priority-medium";
        const missingHtml =
          gap.missing_aspects && gap.missing_aspects.length > 0
            ? `<div class="item-sub-label">Missing Learning Requirements</div>
               <div class="pill-list">${gap.missing_aspects
                 .map((m) => `<span class="pill pill-missing">${escapeHtml(m)}</span>`)
                 .join("")}</div>`
            : "";

        return `
          <article class="item-card ${prioLower === "high" ? "status-gap" : "status-partial"}">
            <div class="item-card-header">
              <div class="item-id">${escapeHtml(gap.standard_id)}</div>
              <span class="status-badge ${prioClass}">${escapeHtml(gap.priority)} Priority</span>
            </div>
            <div class="item-body">
              <div><strong>Explanation:</strong> ${escapeHtml(gap.pedagogical_rationale || "")}</div>
              ${missingHtml}
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderRecommendations(recs) {
    if (!recs || recs.length === 0) {
      el.recommendationsList.innerHTML =
        '<div class="empty-state">No recommendations returned for this analysis.</div>';
      return;
    }

    el.recommendationsList.innerHTML = recs
      .map((rec) => {
        const effortLower = (rec.estimated_effort || "medium").toLowerCase();
        const effortClass =
          effortLower === "high" ? "priority-high" : effortLower === "low" ? "badge-covered" : "priority-medium";
        const targetPills = (rec.target_standards || [])
          .map((t) => `<span class="pill pill-standard">${escapeHtml(t)}</span>`)
          .join("");
        const topicPills = (rec.suggested_topics || [])
          .map((t) => `<span class="pill pill-topic">${escapeHtml(t)}</span>`)
          .join("");

        return `
          <article class="item-card">
            <div class="item-card-header">
              <div class="item-id">${escapeHtml(rec.recommendation_id)}: ${escapeHtml(rec.title)}</div>
              <span class="status-badge ${effortClass}">${escapeHtml(rec.estimated_effort)} Effort</span>
            </div>
            <div class="item-body">
              <div><strong>Action Plan:</strong> ${escapeHtml(rec.action_plan || "")}</div>
              ${
                targetPills
                  ? `<div class="item-sub-label">Target Standards</div><div class="pill-list">${targetPills}</div>`
                  : ""
              }
              ${
                topicPills
                  ? `<div class="item-sub-label">Suggested Learning Topics</div><div class="pill-list">${topicPills}</div>`
                  : ""
              }
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderEvidenceProvenance(matrix) {
    const distinctChunks = new Set();
    matrix.forEach((comp) => {
      (comp.cited_chunk_ids || []).forEach((cid) => distinctChunks.add(cid));
    });

    const courseSourceName = state.courseUploaded && state.courseUploaded.filename
      ? state.courseUploaded.filename
      : null;

    el.evidenceSummaryBar.textContent =
      distinctChunks.size > 0
        ? `${distinctChunks.size} distinct course evidence chunk(s) cited across ${matrix.length} standards.`
        : "No supporting course evidence chunks were cited across the evaluated standards.";

    if (!matrix || matrix.length === 0) {
      el.evidenceTableBody.innerHTML =
        '<tr><td colspan="5" class="empty-state">No standard provenance records available.</td></tr>';
      return;
    }

    el.evidenceTableBody.innerHTML = matrix
      .map((comp) => {
        const stdLabel = comp.standard_id || comp.title || comp.record_id;
        const cids = comp.cited_chunk_ids || [];
        const chunksHtml =
          cids.length > 0
            ? `<div class="pill-list">${cids.map((cid) => `<span class="pill pill-chunk">${escapeHtml(cid)}</span>`).join("")}</div>`
            : '<span class="meta-mono">None</span>';

        // Resolve optional source/page metadata when available without inventing fields
        const stdMeta = state.standardMetaById[comp.standard_id] || state.standardMetaById[comp.record_id] || null;
        const sourceParts = [];
        if (cids.length > 0 && courseSourceName) {
          sourceParts.push(`Course: ${courseSourceName}`);
        }
        if (stdMeta && stdMeta.source_document) {
          const pageSuffix = stdMeta.source_page ? ` (p. ${stdMeta.source_page})` : "";
          sourceParts.push(`Standard: ${stdMeta.source_document}${pageSuffix}`);
        }
        const sourceCell =
          sourceParts.length > 0
            ? sourceParts.map((p) => `<div>${escapeHtml(p)}</div>`).join("")
            : '<span class="meta-mono">See JSON/CSV export</span>';

        const isFailed = comp.evaluation_status === "FAILED" || !comp.status;
        const explanationText = isFailed
          ? `Evaluation failed (${comp.explanation || "technical error"}); no evidence provenance recorded.`
          : comp.explanation || "";

        return `
          <tr>
            <td><strong>${escapeHtml(stdLabel)}</strong></td>
            <td>${statusBadgeHtml(comp)}</td>
            <td>${chunksHtml}</td>
            <td>${sourceCell}</td>
            <td>${escapeHtml(explanationText)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function resetAll() {
    if (state.isBusy) return;
    clearGlobalAlert();
    state.currentAnalysis = null;

    el.courseIdInput.value = "";
    el.courseTextInput.value = "";
    el.standardsTextInput.value = "";

    setInputMode("course", "pdf");
    setInputMode("standards", "pdf");

    el.recentSelect.value = "";
    el.failurePanel.classList.add("hidden");
    el.resultsSection.classList.add("hidden");
    updateReadinessSummary();
  }

  // Event Listeners
  el.modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setInputMode(btn.dataset.target, btn.dataset.mode);
    });
  });

  el.courseFileInput.addEventListener("change", () => {
    const file = el.courseFileInput.files && el.courseFileInput.files[0];
    el.courseFileName.textContent = file ? `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)` : "No file selected";
    clearCoursePreparedState();
    updateReadinessSummary();
  });

  el.standardsFileInput.addEventListener("change", () => {
    const file = el.standardsFileInput.files && el.standardsFileInput.files[0];
    el.standardsFileName.textContent = file ? `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)` : "No file selected";
    clearStandardsPreparedState();
    updateReadinessSummary();
  });

  el.courseIdInput.addEventListener("input", () => {
    if (state.courseIndexedMeta && state.courseIndexedMeta.courseId !== el.courseIdInput.value.trim()) {
      clearCoursePreparedState();
    }
    updateReadinessSummary();
  });

  el.courseTextInput.addEventListener("input", () => {
    clearCoursePreparedState();
    updateReadinessSummary();
  });

  el.standardsTextInput.addEventListener("input", () => {
    clearStandardsPreparedState();
    updateReadinessSummary();
  });

  el.uploadCourseBtn.addEventListener("click", () => {
    submitCourseInput().catch(() => {});
  });

  el.uploadStandardsBtn.addEventListener("click", () => {
    submitStandardsInput().catch(() => {});
  });

  el.runAnalysisBtn.addEventListener("click", handleRunAnalysis);
  el.resetBtn.addEventListener("click", resetAll);

  el.refreshAnalysesBtn.addEventListener("click", loadRecentAnalyses);
  el.recentSelect.addEventListener("change", () => {
    if (el.recentSelect.value) {
      fetchAnalysisById(el.recentSelect.value);
    }
  });

  el.matrixStatusFilter.addEventListener("change", renderCoverageMatrix);
  el.matrixSearchInput.addEventListener("input", renderCoverageMatrix);
  el.gapsPriorityFilter.addEventListener("change", renderPrioritizedGaps);

  el.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.tab;
      el.tabButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      el.tabPanels.forEach((panel) => {
        const match = panel.id === targetId;
        panel.classList.toggle("active", match);
        panel.classList.toggle("hidden", !match);
      });
    });
  });

  // Initialize
  checkHealth();
  loadRecentAnalyses();
  updateReadinessSummary();
})();

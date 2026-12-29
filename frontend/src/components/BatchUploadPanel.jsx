import { useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Loader2,
  Search,
  Upload,
} from "lucide-react";
import { predictBatchCsv } from "../api/client";

function escapeCsvCell(val) {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

function downloadTextFile(filename, content, mimeType = "text/csv;charset=utf-8;") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export default function BatchUploadPanel({ metadata }) {
  const [mode, setMode] = useState("early");
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState("");
  const [batchResult, setBatchResult] = useState(null);
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const fileInputRef = useRef(null);

  const handleFilePick = (file) => {
    setError("");
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a valid .csv file.");
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleFilePick(file);
  };

  const handleDownloadTemplate = () => {
    if (!metadata) return;
    const cols = metadata.modes[mode].features;
    const defaults = metadata.defaults;
    const highRisk = metadata.sample_profiles?.high_risk?.student || {};
    const strong = metadata.sample_profiles?.strong_performer?.student || {};

    const sampleRows = [
      { student_id: "STU-101", ...defaults, ...highRisk },
      { student_id: "STU-102", ...defaults, ...strong },
      {
        student_id: "STU-103",
        ...defaults,
        studytime: 2,
        failures: 1,
        absences: 10,
        goout: 4,
        ...(mode === "midterm" ? { G1: 9, G2: 9 } : {}),
      },
      {
        student_id: "STU-104",
        ...defaults,
        studytime: 3,
        failures: 0,
        absences: 2,
        higher: "yes",
        ...(mode === "midterm" ? { G1: 14, G2: 15 } : {}),
      },
    ];

    const headers = ["student_id", ...cols];
    const csvLines = [
      headers.join(","),
      ...sampleRows.map((row) => headers.map((h) => escapeCsvCell(row[h])).join(",")),
    ];
    downloadTextFile(`sample_students_${mode}.csv`, csvLines.join("\n"));
  };

  const handleRunBatch = async () => {
    if (!selectedFile) {
      setError("Please choose a CSV file before running screening.");
      return;
    }
    setIsUploading(true);
    setError("");
    try {
      const result = await predictBatchCsv(mode, selectedFile);
      setBatchResult(result);
      setFilter("all");
      setQuery("");
    } catch (err) {
      setError(err.message || "Batch screening failed.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleExportResults = () => {
    if (!batchResult?.results?.length) return;
    const headers = [
      "student_id",
      "prediction",
      "risk_probability",
      "confidence_level",
      "key_risk_factors",
    ];
    const lines = [
      headers.join(","),
      ...batchResult.results.map((r) =>
        [
          r.student_id,
          r.prediction,
          r.risk_probability,
          r.confidence_level,
          r.key_risk_factors.join("; "),
        ]
          .map(escapeCsvCell)
          .join(",")
      ),
    ];
    downloadTextFile(`student_risk_results_${batchResult.mode}.csv`, lines.join("\n"));
  };

  const filteredRows = (batchResult?.results || []).filter((r) => {
    if (filter === "at_risk" && r.prediction !== "At-Risk") return false;
    if (filter === "pass" && r.prediction !== "Pass") return false;
    if (query.trim() && !r.student_id.toLowerCase().includes(query.trim().toLowerCase())) {
      return false;
    }
    return true;
  });

  return (
    <div className="space-y-6">
      {/* Upload Card */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Batch Cohort CSV Screening
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Upload a roster CSV to prioritize high-risk students for academic outreach.
            </p>
          </div>
          <button
            type="button"
            onClick={handleDownloadTemplate}
            disabled={!metadata}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 transition-colors cursor-pointer self-start"
          >
            <Download className="h-3.5 w-3.5" />
            Download Sample CSV ({mode})
          </button>
        </div>

        {/* Mode toggle */}
        <div className="inline-flex bg-slate-100 p-1 rounded-xl">
          <button
            type="button"
            onClick={() => setMode("early")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
              mode === "early"
                ? "bg-white text-indigo-700 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Early Warning (No G1/G2)
          </button>
          <button
            type="button"
            onClick={() => setMode("midterm")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
              mode === "midterm"
                ? "bg-white text-teal-700 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Mid-Semester (With G1 &amp; G2)
          </button>
        </div>

        {/* Drag and drop zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`rounded-xl border-2 border-dashed p-8 text-center cursor-pointer transition-colors ${
            isDragging
              ? "border-indigo-500 bg-indigo-50"
              : "border-slate-300 bg-slate-50/70 hover:bg-slate-100/70"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => handleFilePick(e.target.files?.[0])}
          />
          <div className="mx-auto h-11 w-11 rounded-xl bg-white border border-slate-200 flex items-center justify-center mb-3 shadow-sm">
            <Upload className="h-5 w-5 text-indigo-600" />
          </div>
          {selectedFile ? (
            <div>
              <p className="text-sm font-semibold text-slate-900 inline-flex items-center gap-1.5">
                <FileSpreadsheet className="h-4 w-4 text-emerald-600" />
                {selectedFile.name}
              </p>
              <p className="text-xs text-slate-500 mt-1">
                {(selectedFile.size / 1024).toFixed(1)} KB &middot; Click to replace file
              </p>
            </div>
          ) : (
            <div>
              <p className="text-sm font-medium text-slate-800">
                Drop your CSV file here, or <span className="text-indigo-600">browse</span>
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Required columns for {mode}:{" "}
                <span className="font-mono text-slate-600">
                  {mode === "midterm"
                    ? "G1, G2, studytime, failures, absences"
                    : "studytime, failures, absences"}
                </span>{" "}
                (optional fields auto-filled with training defaults)
              </p>
            </div>
          )}
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2.5 p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-sm"
          >
            <AlertCircle className="h-4 w-4 mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex items-center justify-end">
          <button
            type="button"
            onClick={handleRunBatch}
            disabled={isUploading || !selectedFile}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 text-white font-medium text-sm px-5 py-2.5 shadow-sm transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Screening Students...
              </>
            ) : (
              <>
                <FileSpreadsheet className="h-4 w-4" />
                Run Batch Screening
              </>
            )}
          </button>
        </div>
      </div>

      {/* Results Section */}
      {batchResult && (
        <div className="space-y-4">
          {batchResult.warnings?.length > 0 && (
            <div className="p-3.5 rounded-xl bg-amber-50 border border-amber-200 text-amber-800 text-xs space-y-1">
              <div className="font-semibold">Preprocessing Notes:</div>
              {batchResult.warnings.map((w, idx) => (
                <p key={idx}>&bull; {w}</p>
              ))}
            </div>
          )}

          {/* KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500">Total Screened</div>
              <div className="text-2xl font-bold text-slate-900 mt-1 tabular-nums">
                {batchResult.total}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                Model: {batchResult.model_used} ({batchResult.mode})
              </div>
            </div>
            <div className="bg-white rounded-2xl border border-rose-200 p-4 shadow-sm">
              <div className="text-xs font-medium text-rose-600 flex items-center gap-1">
                <AlertTriangle className="h-3.5 w-3.5" />
                Flagged At-Risk
              </div>
              <div className="text-2xl font-bold text-rose-700 mt-1 tabular-nums">
                {batchResult.at_risk_count}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                {batchResult.total
                  ? `${((batchResult.at_risk_count / batchResult.total) * 100).toFixed(1)}% of batch`
                  : "0%"}
              </div>
            </div>
            <div className="bg-white rounded-2xl border border-emerald-200 p-4 shadow-sm">
              <div className="text-xs font-medium text-emerald-600 flex items-center gap-1">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Projected Pass
              </div>
              <div className="text-2xl font-bold text-emerald-700 mt-1 tabular-nums">
                {batchResult.pass_count}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                {batchResult.total
                  ? `${((batchResult.pass_count / batchResult.total) * 100).toFixed(1)}% of batch`
                  : "0%"}
              </div>
            </div>
          </div>

          {/* Filterable Table */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { id: "all", label: `All (${batchResult.total})` },
                  { id: "at_risk", label: `At-Risk (${batchResult.at_risk_count})` },
                  { id: "pass", label: `Pass (${batchResult.pass_count})` },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setFilter(f.id)}
                    className={`px-3 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer ${
                      filter === f.id
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2">
                <div className="relative">
                  <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Filter Student ID..."
                    className="pl-8 pr-3 py-1.5 rounded-lg border border-slate-300 text-xs focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
                  />
                </div>
                <button
                  type="button"
                  onClick={handleExportResults}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export CSV
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Student ID</th>
                    <th className="px-4 py-3">Prediction</th>
                    <th className="px-4 py-3 w-52">Risk Probability</th>
                    <th className="px-4 py-3">Confidence</th>
                    <th className="px-4 py-3">Top Risk Drivers</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredRows.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="px-4 py-8 text-center text-sm text-slate-500">
                        No students match the current filter.
                      </td>
                    </tr>
                  ) : (
                    filteredRows.map((row) => {
                      const isRisk = row.prediction === "At-Risk";
                      const pct = Math.round(row.risk_probability * 1000) / 10;
                      return (
                        <tr key={row.row_index} className="hover:bg-slate-50">
                          <td className="px-4 py-3 font-medium text-slate-900">
                            {row.student_id}
                          </td>
                          <td className="px-4 py-3">
                            <span
                              className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                                isRisk
                                  ? "bg-rose-100 text-rose-800"
                                  : "bg-emerald-100 text-emerald-800"
                              }`}
                            >
                              {row.prediction}
                            </span>
                          </td>
                          <td className="px-4 py-3">
                            <div className="flex items-center gap-2">
                              <div className="flex-1 h-2 bg-slate-200 rounded-full overflow-hidden">
                                <div
                                  className={`h-full rounded-full ${
                                    isRisk ? "bg-rose-500" : "bg-emerald-500"
                                  }`}
                                  style={{ width: `${Math.max(2, pct)}%` }}
                                />
                              </div>
                              <span className="text-xs font-semibold tabular-nums text-slate-700 w-12 text-right">
                                {pct.toFixed(1)}%
                              </span>
                            </div>
                          </td>
                          <td className="px-4 py-3 text-xs text-slate-600">
                            {row.confidence_level}
                          </td>
                          <td className="px-4 py-3">
                            <div className="flex flex-wrap gap-1">
                              {row.key_risk_factors?.length > 0 ? (
                                row.key_risk_factors.map((factor) => (
                                  <span
                                    key={factor}
                                    className="px-2 py-0.5 rounded-md text-[11px] bg-slate-100 text-slate-700 border border-slate-200"
                                  >
                                    {factor}
                                  </span>
                                ))
                              ) : (
                                <span className="text-xs text-slate-400">
                                  No major risk drivers
                                </span>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

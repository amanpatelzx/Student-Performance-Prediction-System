import { useState } from "react";
import {
  AlertCircle,
  Clock,
  Database,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  Trash2,
} from "lucide-react";

function formatTimestamp(iso) {
  if (!iso) return "—";
  try {
    const dt = new Date(iso);
    return dt.toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
  } catch {
    return iso;
  }
}

export default function HistoryPanel({
  predictionHistory,
  batchHistory,
  isLoading,
  error,
  onRefresh,
  onDeletePrediction,
}) {
  const [section, setSection] = useState("predictions");
  const [deletingId, setDeletingId] = useState("");

  const handleDelete = async (id) => {
    setDeletingId(id);
    try {
      await onDeletePrediction(id);
    } finally {
      setDeletingId("");
    }
  };

  return (
    <div className="space-y-5">
      {/* Header bar */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0">
            <Database className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Saved Screening History (MongoDB)
            </h2>
            <p className="text-xs text-slate-500">
              Every prediction and batch CSV screening you run is automatically saved to your account.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-center">
          <div className="inline-flex bg-slate-100 p-1 rounded-xl">
            <button
              type="button"
              onClick={() => setSection("predictions")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer transition-all ${
                section === "predictions"
                  ? "bg-white text-indigo-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Single ({predictionHistory.length})
            </button>
            <button
              type="button"
              onClick={() => setSection("batches")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer transition-all ${
                section === "batches"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Batch Runs ({batchHistory.length})
            </button>
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoading}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-white border border-slate-300 text-slate-700 hover:bg-slate-50 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-xl bg-rose-50 border border-rose-200 p-3.5 text-sm text-rose-800"
        >
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {isLoading ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 flex flex-col items-center justify-center text-slate-500">
          <Loader2 className="h-6 w-6 animate-spin text-indigo-600 mb-2" />
          <span className="text-sm">Loading history from MongoDB...</span>
        </div>
      ) : section === "predictions" ? (
        predictionHistory.length === 0 ? (
          <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-12 text-center">
            <Clock className="h-8 w-8 text-slate-400 mx-auto mb-3" />
            <h3 className="text-sm font-semibold text-slate-800">
              No saved predictions yet
            </h3>
            <p className="text-xs text-slate-500 mt-1">
              Run a prediction from the Single Student Predictor tab and it will appear here automatically.
            </p>
          </div>
        ) : (
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-3">Date &amp; Time</th>
                    <th className="px-4 py-3">Mode</th>
                    <th className="px-4 py-3">Prediction</th>
                    <th className="px-4 py-3 w-44">Risk Probability</th>
                    <th className="px-4 py-3">Model</th>
                    <th className="px-4 py-3">Top Risk Drivers</th>
                    <th className="px-4 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {predictionHistory.map((item) => {
                    const isRisk = item.prediction === "At-Risk";
                    const pct = Math.round(item.risk_probability * 1000) / 10;
                    const drivers = (item.top_factors || [])
                      .filter((f) => f.direction === "increases_risk")
                      .slice(0, 3);
                    return (
                      <tr key={item.id} className="hover:bg-slate-50">
                        <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                          {formatTimestamp(item.created_at)}
                        </td>
                        <td className="px-4 py-3">
                          <span className="px-2 py-0.5 rounded-md text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                            {item.mode}
                          </span>
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                              isRisk
                                ? "bg-rose-100 text-rose-800"
                                : "bg-emerald-100 text-emerald-800"
                            }`}
                          >
                            {item.prediction}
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
                            <span className="text-xs font-semibold tabular-nums text-slate-700 w-11 text-right">
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                        </td>
                        <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                          {item.model_used}
                        </td>
                        <td className="px-4 py-3">
                          <div className="flex flex-wrap gap-1">
                            {drivers.length > 0 ? (
                              drivers.map((d) => (
                                <span
                                  key={d.feature}
                                  className="px-2 py-0.5 rounded-md text-[11px] bg-slate-100 text-slate-700 border border-slate-200"
                                >
                                  {d.label}
                                </span>
                              ))
                            ) : (
                              <span className="text-xs text-slate-400">Low risk profile</span>
                            )}
                          </div>
                        </td>
                        <td className="px-4 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => handleDelete(item.id)}
                            disabled={deletingId === item.id}
                            aria-label="Delete prediction record"
                            className="inline-flex items-center justify-center p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-colors cursor-pointer disabled:opacity-50"
                          >
                            {deletingId === item.id ? (
                              <Loader2 className="h-4 w-4 animate-spin" />
                            ) : (
                              <Trash2 className="h-4 w-4" />
                            )}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )
      ) : batchHistory.length === 0 ? (
        <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-12 text-center">
          <FileSpreadsheet className="h-8 w-8 text-slate-400 mx-auto mb-3" />
          <h3 className="text-sm font-semibold text-slate-800">
            No batch screenings yet
          </h3>
          <p className="text-xs text-slate-500 mt-1">
            Upload a CSV roster in the Batch CSV Screening tab to store run summaries here.
          </p>
        </div>
      ) : (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-3">Date &amp; Time</th>
                  <th className="px-4 py-3">File</th>
                  <th className="px-4 py-3">Mode</th>
                  <th className="px-4 py-3 text-right">Total</th>
                  <th className="px-4 py-3 text-right">At-Risk</th>
                  <th className="px-4 py-3 text-right">Pass</th>
                  <th className="px-4 py-3">Top Flagged IDs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {batchHistory.map((run) => (
                  <tr key={run.id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 text-xs text-slate-600 whitespace-nowrap">
                      {formatTimestamp(run.created_at)}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900">
                      {run.filename}
                    </td>
                    <td className="px-4 py-3">
                      <span className="px-2 py-0.5 rounded-md text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                        {run.mode}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right text-slate-700">{run.total}</td>
                    <td className="px-4 py-3 text-right font-semibold text-rose-700">
                      {run.at_risk_count}
                    </td>
                    <td className="px-4 py-3 text-right font-semibold text-emerald-700">
                      {run.pass_count}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1">
                        {run.top_flagged_ids?.length > 0 ? (
                          run.top_flagged_ids.map((sid) => (
                            <span
                              key={sid}
                              className="px-2 py-0.5 rounded-md text-[11px] bg-rose-50 text-rose-700 border border-rose-200"
                            >
                              {sid}
                            </span>
                          ))
                        ) : (
                          <span className="text-xs text-slate-400">None flagged</span>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

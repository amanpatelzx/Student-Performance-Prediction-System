import { useState } from "react";
import { Award, Info, Layers, Scale } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const METRIC_KEYS = [
  { key: "accuracy", label: "Accuracy", color: "#64748b" },
  { key: "precision", label: "Precision", color: "#0d9488" },
  { key: "recall", label: "Recall", color: "#e11d48" },
  { key: "f1", label: "F1-Score", color: "#4f46e5" },
  { key: "roc_auc", label: "ROC-AUC", color: "#f59e0b" },
];

function fmtPct(v) {
  return `${(Number(v) * 100).toFixed(1)}%`;
}

export default function ModelComparisonPanel({ metrics }) {
  const [selectedMode, setSelectedMode] = useState("early");

  if (!metrics) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 p-8 text-center text-sm text-slate-500">
        Loading model metrics from backend...
      </div>
    );
  }

  const ds = metrics.dataset_summary;
  const dist = ds.class_distribution;
  const leakage = metrics.leakage_comparison;
  const modeData = metrics.modes[selectedMode];
  const bestName = modeData.best_model;
  const bestCm = modeData.best_metrics.confusion_matrix;

  const modelNames = Object.keys(modeData.models);
  const groupedChartData = modelNames.map((name) => ({
    name,
    accuracy: Number((modeData.models[name].accuracy * 100).toFixed(1)),
    precision: Number((modeData.models[name].precision * 100).toFixed(1)),
    recall: Number((modeData.models[name].recall * 100).toFixed(1)),
    f1: Number((modeData.models[name].f1 * 100).toFixed(1)),
    roc_auc: Number((modeData.models[name].roc_auc * 100).toFixed(1)),
  }));

  const globalImportanceData = (modeData.global_feature_importances || [])
    .slice(0, 10)
    .map((item) => ({
      ...item,
      pct: Number((item.importance * 100).toFixed(1)),
      shortLabel: item.label.length > 24 ? `${item.label.slice(0, 22)}…` : item.label,
    }));

  return (
    <div className="space-y-6">
      {/* Dataset summary strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="text-xs font-medium text-slate-500">Total Students</div>
          <div className="text-2xl font-bold text-slate-900 mt-1 tabular-nums">
            {ds.rows_after_dedup}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {ds.duplicates_removed} duplicate(s) removed
          </div>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="text-xs font-medium text-slate-500">Pass (G3 &ge; 10)</div>
          <div className="text-2xl font-bold text-emerald-700 mt-1 tabular-nums">
            {dist.pass_count}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {fmtPct(dist.pass_rate)} of cohort
          </div>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="text-xs font-medium text-slate-500">At-Risk (G3 &lt; 10)</div>
          <div className="text-2xl font-bold text-rose-700 mt-1 tabular-nums">
            {dist.at_risk_count}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {fmtPct(dist.at_risk_rate)} positive class
          </div>
        </div>
        <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
          <div className="text-xs font-medium text-slate-500">Holdout Split</div>
          <div className="text-2xl font-bold text-indigo-700 mt-1 tabular-nums">
            {ds.train_rows} / {ds.test_rows}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Stratified 80/20 + 5-fold CV
          </div>
        </div>
      </div>

      {/* Leakage Analysis Callout */}
      <div className="bg-white rounded-2xl border border-indigo-200 shadow-sm overflow-hidden">
        <div className="bg-indigo-50/70 px-5 py-3 border-b border-indigo-200 flex items-center gap-2">
          <Scale className="h-4 w-4 text-indigo-700" />
          <h2 className="text-sm font-semibold text-indigo-950">
            Data Leakage Analysis: Early Warning vs. Mid-Semester Tracking
          </h2>
        </div>
        <div className="p-5 grid grid-cols-1 lg:grid-cols-3 gap-4 items-center">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
              Early Warning (No G1 / G2)
            </div>
            <div className="text-sm font-medium text-slate-800 mt-1">
              Winner: {leakage.early_best_model}
            </div>
            <div className="mt-2 flex items-baseline gap-4 tabular-nums">
              <div>
                <span className="text-xs text-slate-500 block">F1-Score</span>
                <span className="text-xl font-bold text-slate-900">
                  {fmtPct(leakage.early_f1)}
                </span>
              </div>
              <div>
                <span className="text-xs text-slate-500 block">ROC-AUC</span>
                <span className="text-xl font-bold text-slate-900">
                  {fmtPct(leakage.early_roc_auc)}
                </span>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-teal-200 bg-teal-50/60 p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-teal-800">
              Mid-Semester (With G1 &amp; G2)
            </div>
            <div className="text-sm font-medium text-slate-800 mt-1">
              Winner: {leakage.midterm_best_model}
            </div>
            <div className="mt-2 flex items-baseline gap-4 tabular-nums">
              <div>
                <span className="text-xs text-slate-600 block">F1-Score</span>
                <span className="text-xl font-bold text-teal-900">
                  {fmtPct(leakage.midterm_f1)}
                </span>
              </div>
              <div>
                <span className="text-xs text-slate-600 block">ROC-AUC</span>
                <span className="text-xl font-bold text-teal-900">
                  {fmtPct(leakage.midterm_roc_auc)}
                </span>
              </div>
            </div>
          </div>

          <div className="space-y-2 text-sm text-slate-700">
            <div className="flex flex-wrap gap-2">
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200 tabular-nums">
                F1 Change: {leakage.f1_gain_with_prior_grades >= 0 ? "+" : ""}
                {(leakage.f1_gain_with_prior_grades * 100).toFixed(1)} pts
              </span>
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200 tabular-nums">
                AUC Change: {leakage.roc_auc_gain_with_prior_grades >= 0 ? "+" : ""}
                {(leakage.roc_auc_gain_with_prior_grades * 100).toFixed(1)} pts
              </span>
            </div>
            <p className="text-xs leading-relaxed text-slate-600">
              {leakage.explanation}
            </p>
          </div>
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-slate-500" />
          <h2 className="text-base font-semibold text-slate-900">
            Holdout Model Benchmark
          </h2>
        </div>
        <div className="inline-flex bg-slate-200/70 p-1 rounded-xl self-start">
          <button
            type="button"
            onClick={() => setSelectedMode("early")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
              selectedMode === "early"
                ? "bg-white text-indigo-700 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Early Warning
          </button>
          <button
            type="button"
            onClick={() => setSelectedMode("midterm")}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all cursor-pointer ${
              selectedMode === "midterm"
                ? "bg-white text-teal-700 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Mid-Semester (G1 &amp; G2)
          </button>
        </div>
      </div>

      {/* Table + Selection Rule */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 border-b border-slate-200 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3 text-right">5-Fold CV F1</th>
                <th className="px-4 py-3 text-right">Accuracy</th>
                <th className="px-4 py-3 text-right">Precision</th>
                <th className="px-4 py-3 text-right">Recall (At-Risk)</th>
                <th className="px-4 py-3 text-right">F1-Score</th>
                <th className="px-4 py-3 text-right">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {modelNames.map((name) => {
                const m = modeData.models[name];
                const isWinner = name === bestName;
                return (
                  <tr
                    key={name}
                    className={isWinner ? "bg-indigo-50/50" : "hover:bg-slate-50"}
                  >
                    <td className="px-4 py-3 font-medium text-slate-900">
                      <div className="flex items-center gap-2">
                        <span>{name}</span>
                        {isWinner && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold bg-indigo-100 text-indigo-800">
                            <Award className="h-3 w-3" />
                            Selected
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right text-slate-600">
                      {fmtPct(m.cv_f1_mean)} &plusmn; {(m.cv_f1_std * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 text-right text-slate-700">{fmtPct(m.accuracy)}</td>
                    <td className="px-4 py-3 text-right text-slate-700">{fmtPct(m.precision)}</td>
                    <td className="px-4 py-3 text-right text-slate-700">{fmtPct(m.recall)}</td>
                    <td className="px-4 py-3 text-right font-semibold text-indigo-700">
                      {fmtPct(m.f1)}
                    </td>
                    <td className="px-4 py-3 text-right text-slate-700">{fmtPct(m.roc_auc)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="px-4 py-2.5 bg-slate-50 border-t border-slate-200 flex items-center gap-2 text-xs text-slate-500">
          <Info className="h-3.5 w-3.5 shrink-0" />
          <span>
            Selection rule: {metrics.selection_rule} Positive class = At-Risk (G3 &lt; 10).{" "}
            Excluded columns: {modeData.excluded_columns.join(", ")}.
          </span>
        </div>
      </div>

      {/* Grouped Bar Chart */}
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
        <h3 className="text-sm font-semibold text-slate-900 mb-1">
          Metric Comparison Across Models (%)
        </h3>
        <p className="text-xs text-slate-500 mb-4">
          Holdout test set performance for {modeData.display_name} ({ds.test_rows} unseen students)
        </p>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={groupedChartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#334155" }} />
              <YAxis
                domain={[0, 100]}
                tick={{ fontSize: 11, fill: "#64748b" }}
                tickFormatter={(v) => `${v}%`}
              />
              <Tooltip formatter={(value) => `${value}%`} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {METRIC_KEYS.map((mk) => (
                <Bar
                  key={mk.key}
                  dataKey={mk.key}
                  name={mk.label}
                  fill={mk.color}
                  radius={[4, 4, 0, 0]}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Confusion Matrix + Global Top Features */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Confusion Matrix — {bestName}
            </h3>
            <p className="text-xs text-slate-500">
              Holdout test predictions ({ds.test_rows} students)
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center text-xs">
            <div />
            <div className="font-semibold text-slate-600 pb-1">Predicted Pass</div>
            <div className="font-semibold text-slate-600 pb-1">Predicted At-Risk</div>

            <div className="font-semibold text-slate-600 flex items-center justify-end pr-2">
              Actual Pass
            </div>
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-4">
              <div className="text-2xl font-bold text-emerald-700 tabular-nums">
                {bestCm.tn}
              </div>
              <div className="text-[11px] font-medium text-emerald-800 mt-1">
                True Negative
              </div>
            </div>
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-4">
              <div className="text-2xl font-bold text-amber-700 tabular-nums">
                {bestCm.fp}
              </div>
              <div className="text-[11px] font-medium text-amber-800 mt-1">
                False Alarm (FP)
              </div>
            </div>

            <div className="font-semibold text-slate-600 flex items-center justify-end pr-2">
              Actual At-Risk
            </div>
            <div className="rounded-xl bg-rose-50 border border-rose-200 p-4">
              <div className="text-2xl font-bold text-rose-700 tabular-nums">
                {bestCm.fn}
              </div>
              <div className="text-[11px] font-medium text-rose-800 mt-1">
                Missed Risk (FN)
              </div>
            </div>
            <div className="rounded-xl bg-indigo-50 border border-indigo-200 p-4">
              <div className="text-2xl font-bold text-indigo-700 tabular-nums">
                {bestCm.tp}
              </div>
              <div className="text-[11px] font-medium text-indigo-800 mt-1">
                Caught At-Risk (TP)
              </div>
            </div>
          </div>

          <p className="text-xs text-slate-500">
            Caught{" "}
            <span className="font-semibold text-slate-800">
              {bestCm.tp} of {bestCm.tp + bestCm.fn}
            </span>{" "}
            at-risk students in the holdout test set (Recall:{" "}
            <span className="font-semibold text-slate-800">
              {fmtPct(modeData.best_metrics.recall)}
            </span>
            ).
          </p>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">
            Global Top Feature Importances — {bestName}
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Aggregated to original raw features (relative share %)
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={globalImportanceData}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 8, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  tickFormatter={(v) => `${v}%`}
                />
                <YAxis
                  type="category"
                  dataKey="shortLabel"
                  width={150}
                  tick={{ fontSize: 11, fill: "#334155" }}
                />
                <Tooltip formatter={(value) => `${value}%`} />
                <Bar
                  dataKey="pct"
                  name="Relative Importance"
                  fill={selectedMode === "early" ? "#4f46e5" : "#0d9488"}
                  radius={[0, 4, 4, 0]}
                  barSize={16}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}

import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Lightbulb,
  Loader2,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import FactorImpactChart from "./FactorImpactChart";

export default function RiskResultCard({ result, isPredicting }) {
  if (isPredicting) {
    return (
      <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-10 flex flex-col items-center justify-center min-h-[420px] text-center">
        <Loader2 className="h-8 w-8 text-indigo-600 animate-spin mb-3" />
        <p className="text-sm font-medium text-slate-800">
          Computing risk probability &amp; local explanations...
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Running pipeline inference and factor attribution
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-10 flex flex-col items-center justify-center min-h-[420px] text-center">
        <div className="h-12 w-12 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center mb-4">
          <TrendingUp className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold text-slate-900">
          Ready for Student Risk Analysis
        </h3>
        <p className="text-sm text-slate-500 mt-1.5 max-w-sm">
          Use a quick-fill demo profile or adjust the student inputs, then click{" "}
          <span className="font-medium text-slate-700">Predict Student Risk</span> to view
          the probability, factor impacts, and tailored study tips.
        </p>
      </div>
    );
  }

  const isAtRisk = result.prediction === "At-Risk";
  const pct = Math.round(result.risk_probability * 1000) / 10;

  return (
    <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden flex flex-col">
      {/* Top verdict banner */}
      <div
        className={`p-5 border-b ${
          isAtRisk
            ? "bg-rose-50/70 border-rose-200"
            : "bg-emerald-50/70 border-emerald-200"
        }`}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className={`h-11 w-11 rounded-xl flex items-center justify-center shrink-0 ${
                isAtRisk
                  ? "bg-rose-600 text-white"
                  : "bg-emerald-600 text-white"
              }`}
            >
              {isAtRisk ? (
                <AlertTriangle className="h-6 w-6" />
              ) : (
                <CheckCircle2 className="h-6 w-6" />
              )}
            </div>
            <div>
              <div className="text-xs font-medium uppercase tracking-wider text-slate-500">
                Predicted Outcome
              </div>
              <div className="flex items-center gap-2 mt-0.5">
                <span
                  className={`text-xl font-bold tracking-tight ${
                    isAtRisk ? "text-rose-700" : "text-emerald-700"
                  }`}
                >
                  {result.prediction}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                    isAtRisk
                      ? "bg-rose-100 text-rose-800"
                      : "bg-emerald-100 text-emerald-800"
                  }`}
                >
                  {result.mode === "early" ? "Early Warning" : "Mid-Semester"}
                </span>
              </div>
            </div>
          </div>

          <div className="text-right">
            <div className="text-xs font-medium text-slate-500">Risk Probability</div>
            <div
              className={`text-2xl font-bold tabular-nums ${
                isAtRisk ? "text-rose-700" : "text-emerald-700"
              }`}
            >
              {pct.toFixed(1)}%
            </div>
          </div>
        </div>

        {/* Animated probability bar with 50% threshold line */}
        <div className="mt-4">
          <div className="relative h-3.5 w-full rounded-full bg-white/90 border border-slate-200 overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-700 ease-out ${
                isAtRisk
                  ? pct >= 75
                    ? "bg-rose-600"
                    : "bg-amber-500"
                  : "bg-emerald-500"
              }`}
              style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
            />
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-slate-700/70"
              style={{ left: "50%" }}
              title="Decision threshold: 50%"
            />
          </div>
          <div className="flex justify-between text-[11px] text-slate-500 mt-1 tabular-nums">
            <span>0% (Low Risk)</span>
            <span>50% Threshold</span>
            <span>100% (High Risk)</span>
          </div>
        </div>

        {/* Model & confidence badges */}
        <div className="flex flex-wrap items-center gap-2 mt-4">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-white text-slate-700 border border-slate-200">
            <Cpu className="h-3.5 w-3.5 text-indigo-600" />
            {result.model_used}
          </span>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-white text-slate-700 border border-slate-200">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-600" />
            Confidence: {result.confidence_level}
          </span>
          <span
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs text-slate-600 bg-white/70 border border-slate-200"
            title="Attribution method used for local feature impacts"
          >
            Explainer: {result.explainer_method.replace(/_/g, " ")}
          </span>
        </div>
      </div>

      {/* Body: Chart + Recommendations */}
      <div className="p-5 space-y-6">
        {result.warnings?.length > 0 && (
          <div className="p-3 rounded-lg bg-amber-50 border border-amber-200 text-amber-800 text-xs space-y-1">
            {result.warnings.map((w, i) => (
              <p key={i}>{w}</p>
            ))}
          </div>
        )}

        <FactorImpactChart factors={result.top_factors} />

        {/* Recommended Actions */}
        <div className="rounded-xl bg-indigo-50/60 border border-indigo-200 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-indigo-900">
            <Lightbulb className="h-4 w-4 text-indigo-600" />
            Recommended Academic Actions
          </div>
          <ul className="space-y-2">
            {result.recommendations.map((tip, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 text-sm text-slate-700 leading-relaxed"
              >
                <span className="mt-1 h-5 w-5 rounded-full bg-indigo-100 text-indigo-700 text-xs font-semibold flex items-center justify-center shrink-0">
                  {idx + 1}
                </span>
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

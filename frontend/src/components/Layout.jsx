import {
  Activity,
  BarChart3,
  FileSpreadsheet,
  GraduationCap,
  Wifi,
  WifiOff,
} from "lucide-react";

const TABS = [
  { id: "predict", label: "Single Student Predictor", icon: Activity },
  { id: "insights", label: "Model Insights & Leakage Analysis", icon: BarChart3 },
  { id: "batch", label: "Batch CSV Screening", icon: FileSpreadsheet },
];

export default function Layout({
  activeTab,
  onTabChange,
  health,
  apiError,
  children,
}) {
  const isOnline = health?.status === "ok" && !apiError;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 py-4">
            <div className="flex items-center gap-3">
              <div className="h-10 w-10 rounded-xl bg-indigo-600 text-white flex items-center justify-center shadow-sm shrink-0">
                <GraduationCap className="h-6 w-6" />
              </div>
              <div>
                <h1 className="text-lg sm:text-xl font-semibold tracking-tight text-slate-900">
                  AI-Driven Student Performance Prediction System
                </h1>
                <p className="text-xs sm:text-sm text-slate-500">
                  Explainable early-warning risk screening &middot; Target: At-Risk (G3 &lt; 10 / 20)
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 self-start sm:self-center">
              <span
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                  isOnline
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : "bg-rose-50 text-rose-700 border-rose-200"
                }`}
              >
                {isOnline ? (
                  <Wifi className="h-3.5 w-3.5" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5" />
                )}
                {isOnline ? "API Connected" : "API Offline"}
              </span>
            </div>
          </div>

          <nav
            className="flex gap-1 overflow-x-auto -mb-px"
            aria-label="Dashboard sections"
          >
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onTabChange(tab.id)}
                  className={`inline-flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
                    isActive
                      ? "border-indigo-600 text-indigo-700"
                      : "border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {children}
      </main>

      <footer className="border-t border-slate-200 bg-white py-4 mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            UCI Student Performance Dataset (ID 320) &middot; Dual leakage-aware pipelines
          </span>
          <span>
            {health?.versions?.python
              ? `Python ${health.versions.python} · scikit-learn ${health.versions.scikit_learn} · XGBoost ${health.versions.xgboost} · SHAP ${health.versions.shap}`
              : "FastAPI + scikit-learn + XGBoost + SHAP"}
          </span>
        </div>
      </footer>
    </div>
  );
}

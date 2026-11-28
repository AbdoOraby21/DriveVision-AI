import DevCredit from "./components/DevCredit";
import {
  BrowserRouter,
  Routes,
  Route,
  NavLink,
  useLocation,
  Navigate,
} from "react-router-dom";
import {
  Activity,
  BrainCircuit,
  CarFront,
  ChartNoAxesCombined,
  Cpu,
  Eye,
  Gauge,
  Image as ImageIcon,
  Layers3,
  LayoutDashboard,
  Settings,
  Video,
  Trophy,
  FileChartColumn,
  ChevronRight,
} from "lucide-react";

import ImageSegmentation from "./pages/ImageSegmentation";
import VideoSegmentation from "./pages/VideoSegmentation";

// ==================== EXPERIMENT DATA ====================

const models = [
  {
    id: "EXP 01",
    name: "Baseline",
    miou: 34.7134,
    accuracy: 88.9206,
    color: "bg-blue-500",
    gradient: "from-blue-500 to-blue-600",
  },
  {
    id: "EXP 02",
    name: "Augmentation",
    miou: 33.5965,
    accuracy: 88.6901,
    color: "bg-purple-500",
    gradient: "from-purple-500 to-purple-600",
  },
  {
    id: "EXP 03",
    name: "Class Weighted Loss",
    miou: 37.3366,
    accuracy: 87.4565,
    color: "bg-emerald-400",
    gradient: "from-emerald-400 to-teal-500",
  },
];

// ==================== NAVIGATION ====================

const navigation = [
  { name: "Dashboard", path: "/", icon: LayoutDashboard },
  { name: "Image Segmentation", path: "/segmentation", icon: ImageIcon },
  { name: "Video Segmentation", path: "/video-segmentation", icon: Video },
  { name: "Model Comparison", path: "/comparison", icon: ChartNoAxesCombined },
  { name: "Performance", path: "/performance", icon: Gauge },
  { name: "Classes Explorer", path: "/classes", icon: Layers3 },
];

const enabledRoutes = [
  "/",
  "/segmentation",
  "/video-segmentation",
];

// ==================== STAT CARD ====================

function StatCard({ title, value, subtitle, icon: Icon, color }) {
  return (
    <div className="group rounded-2xl border border-slate-800/80 bg-gradient-to-br from-slate-900 to-[#101c31] p-5 transition duration-300 hover:-translate-y-1 hover:border-slate-700">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-slate-400">{title}</p>

        <div className={`rounded-full p-3 ${color}`}>
          <Icon size={23} />
        </div>
      </div>

      <h2 className="mt-4 text-3xl font-bold tracking-tight text-white">
        {value}
      </h2>

      <p className="mt-2 text-xs text-slate-500">{subtitle}</p>
    </div>
  );
}

// ==================== HERO ====================

function HeroBanner() {
  return (
    <section className="relative isolate overflow-hidden rounded-2xl border border-blue-500/15 bg-gradient-to-r from-[#101b31] via-[#102747] to-[#07172c] p-7 lg:p-9">
      <div className="pointer-events-none absolute -right-10 -top-20 h-64 w-64 rounded-full bg-blue-500/10 blur-3xl" />
      <div className="pointer-events-none absolute bottom-0 right-1/4 h-32 w-64 rounded-full bg-emerald-400/10 blur-3xl" />

      {/* Decorative road illustration */}

      <div className="pointer-events-none absolute bottom-0 right-0 top-0 hidden w-[48%] overflow-hidden md:block">
        <div className="absolute inset-0 bg-gradient-to-r from-[#10233d] via-transparent to-transparent" />

        <div className="absolute bottom-0 left-0 right-0 h-20 -skew-y-6 border-t border-blue-400/20 bg-gradient-to-b from-slate-800/40 to-slate-950/70" />

        <div className="absolute bottom-0 left-1/2 h-20 w-1 -translate-x-1/2 border-l-2 border-dashed border-slate-400/40" />

        {[0, 1, 2, 3, 4].map((item) => (
          <div
            key={item}
            className="absolute bottom-12 h-16 w-10 rounded-t-full border border-emerald-400/30 bg-emerald-400/10"
            style={{
              right: `${item * 17 + 5}%`,
              height: `${55 + (item % 3) * 22}px`,
            }}
          >
            <div className="absolute -top-5 left-1/2 h-10 w-14 -translate-x-1/2 rounded-full border border-emerald-400/30 bg-emerald-400/10" />
          </div>
        ))}

        <div className="absolute bottom-5 right-[24%] text-blue-400/70">
          <CarFront size={100} strokeWidth={1.2} />
        </div>

        <div className="absolute right-[55%] top-8 h-24 w-20 rounded-xl border border-purple-400/30 bg-purple-500/10" />
        <div className="absolute right-[18%] top-5 h-28 w-20 rounded-xl border border-emerald-400/30 bg-emerald-500/10" />
      </div>

      <div className="relative z-10 max-w-2xl">
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-emerald-400">
          <span className="h-2 w-2 rounded-full bg-emerald-400" />
          Welcome to DriveVision AI
        </div>

        <h1 className="text-2xl font-bold leading-tight text-white md:text-4xl">
          Semantic Segmentation Dashboard
        </h1>

        <p className="mt-4 max-w-xl text-sm leading-7 text-slate-300">
          Analyze road scenes, compare deep learning models, and explore
          pixel-level predictions with AI-powered computer vision.
        </p>

        <div className="mt-6 flex flex-wrap gap-3">
          <NavLink
            to="/segmentation"
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400"
          >
            <ImageIcon size={17} />
            Start Segmentation
            <ChevronRight size={16} />
          </NavLink>

          <NavLink
            to="/video-segmentation"
            className="inline-flex items-center gap-2 rounded-xl border border-blue-400/30 bg-blue-500/10 px-5 py-3 text-sm font-semibold text-blue-300 transition hover:bg-blue-500/20"
          >
            <Video size={17} />
            Video Analysis
            <ChevronRight size={16} />
          </NavLink>

          <span className="inline-flex items-center gap-2 rounded-xl border border-slate-600/70 bg-slate-900/40 px-4 py-3 text-xs text-slate-300">
            <BrainCircuit size={16} className="text-blue-400" />
            U-Net + ResNet34
          </span>
        </div>
      </div>
    </section>
  );
}

// ==================== EXPERIMENT COMPARISON ====================

function ExperimentComparison() {
  return (
    <section className="rounded-2xl border border-slate-800/80 bg-gradient-to-br from-slate-900 to-[#101a2d] p-6">
      <div className="flex items-center gap-3">
        <div className="rounded-lg bg-blue-500/10 p-2 text-blue-400">
          <ChartNoAxesCombined size={22} />
        </div>

        <div>
          <h3 className="font-bold text-white">Experiment Comparison</h3>
          <p className="mt-1 text-xs text-slate-500">
            Test Mean Intersection over Union
          </p>
        </div>
      </div>

      <div className="mt-8 space-y-7">
        {models.map((model) => (
          <div key={model.id}>
            <div className="mb-2 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <span className="text-sm font-bold text-white">
                  {model.id}
                </span>

                <span className="ml-2 text-xs text-slate-400">
                  {model.name}
                </span>
              </div>

              <span className="text-sm font-bold text-white">
                {model.miou.toFixed(2)}%
              </span>
            </div>

            <div className="h-3 overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full rounded-full bg-gradient-to-r ${model.gradient} transition-all duration-700`}
                style={{ width: `${model.miou}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

// ==================== BEST MODEL ====================

function BestModelCard() {
  return (
    <section className="relative overflow-hidden rounded-2xl border border-emerald-500/25 bg-gradient-to-br from-[#073c36] via-[#092c31] to-[#101a2b] p-6">
      <div className="pointer-events-none absolute -right-12 -top-12 h-48 w-48 rounded-full bg-emerald-400/10 blur-3xl" />

      <div className="relative">
        <div className="flex items-center gap-3 text-emerald-400">
          <Trophy size={25} />
          <span className="text-sm font-bold">Current Best Model</span>
        </div>

        <div className="mt-7 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-3xl font-bold text-white">
              Experiment 03
            </h2>

            <p className="mt-2 text-sm text-slate-300">
              Class Weighted Loss
            </p>
          </div>

          <div className="rounded-2xl border border-emerald-400/20 bg-emerald-400/10 p-4 text-emerald-400">
            <CarFront size={43} strokeWidth={1.3} />
          </div>
        </div>

        <div className="my-6 border-t border-emerald-500/20" />

        <p className="text-xs text-slate-400">Test mIoU</p>

        <p className="mt-1 text-5xl font-bold tracking-tight text-emerald-400">
          37.34%
        </p>

        <div className="mt-5 flex items-start gap-2 text-xs leading-5 text-slate-300">
          <Trophy size={15} className="mt-0.5 shrink-0 text-amber-400" />
          Highest test mIoU among the three trained experiments so far.
        </div>
      </div>
    </section>
  );
}

// ==================== PERFORMANCE TABLE ====================

function PerformanceTable() {
  return (
    <section className="rounded-2xl border border-slate-800/80 bg-gradient-to-br from-slate-900 to-[#101a2d] p-6">
      <div className="flex items-center gap-3">
        <div className="rounded-lg bg-blue-500/10 p-2 text-blue-400">
          <FileChartColumn size={22} />
        </div>

        <div>
          <h3 className="font-bold text-white">
            Model Performance Summary
          </h3>

          <p className="mt-1 text-xs text-slate-500">
            Evaluation results on the CamVid test set
          </p>
        </div>
      </div>

      <div className="mt-6 overflow-x-auto">
        <table className="w-full min-w-[650px] text-left text-sm">
          <thead>
            <tr className="border-b border-slate-700 bg-slate-800/50 text-xs text-slate-400">
              <th className="rounded-l-lg px-4 py-3 font-medium">Experiment</th>
              <th className="px-4 py-3 font-medium">Method</th>
              <th className="px-4 py-3 font-medium">mIoU</th>
              <th className="px-4 py-3 font-medium">Pixel Accuracy</th>
              <th className="rounded-r-lg px-4 py-3 font-medium">Status</th>
            </tr>
          </thead>

          <tbody>
            {models.map((model) => (
              <tr
                key={model.id}
                className="border-b border-slate-800/70 transition hover:bg-slate-800/30 last:border-0"
              >
                <td className="px-4 py-4 font-semibold text-white">
                  {model.id}
                </td>

                <td className="px-4 py-4 text-slate-400">
                  {model.name}
                </td>

                <td className="px-4 py-4 font-semibold text-slate-200">
                  {model.miou.toFixed(2)}%
                </td>

                <td className="px-4 py-4 text-slate-300">
                  {model.accuracy.toFixed(2)}%
                </td>

                <td className="px-4 py-4">
                  {model.id === "EXP 03" ? (
                    <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-400">
                      Best mIoU
                    </span>
                  ) : model.id === "EXP 01" ? (
                    <span className="rounded-full border border-blue-500/20 bg-blue-500/10 px-3 py-1 text-xs font-semibold text-blue-400">
                      Best Accuracy
                    </span>
                  ) : (
                    <span className="text-xs text-slate-500">
                      Evaluated
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// ==================== DASHBOARD ====================

function Dashboard() {
  return (
    <div className="mx-auto max-w-[1600px] space-y-6 p-5 lg:p-8">
      <HeroBanner />

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          title="Available Models"
          value="03"
          subtitle="Trained experiments"
          icon={BrainCircuit}
          color="bg-blue-500/15 text-blue-400"
        />

        <StatCard
          title="Best Test mIoU"
          value="37.34%"
          subtitle="Experiment 03"
          icon={ChartNoAxesCombined}
          color="bg-emerald-500/15 text-emerald-400"
        />

        <StatCard
          title="Best Pixel Accuracy"
          value="88.92%"
          subtitle="Experiment 01"
          icon={Activity}
          color="bg-purple-500/15 text-purple-400"
        />

        <StatCard
          title="Dataset Classes"
          value="31"
          subtitle="CamVid semantic classes"
          icon={Layers3}
          color="bg-amber-500/15 text-amber-400"
        />
      </section>

      <section className="grid gap-5 xl:grid-cols-[1.5fr_1fr]">
        <ExperimentComparison />
        <BestModelCard />
      </section>

      <PerformanceTable />

    
    </div>
  );
}

// ==================== APPLICATION LAYOUT ====================

function AppLayout() {
  const location = useLocation();

  const currentPage =
    navigation.find((item) => item.path === location.pathname)?.name ||
    "Dashboard";

  return (
    <div className="min-h-screen bg-[#080f1d] text-slate-100">
      <div className="flex min-h-screen">

        {/* SIDEBAR */}

        <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-[#0a1425] p-5 lg:flex">
          <div className="mb-10 flex items-center gap-3">
            <div className="rounded-xl bg-emerald-500/15 p-2.5 text-emerald-400">
              <Eye size={29} />
            </div>

            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">
                DriveVision
              </h1>

              <p className="text-[11px] text-slate-500">
                AI Segmentation Platform
              </p>
            </div>
          </div>

          <p className="mb-4 px-3 text-xs font-bold uppercase tracking-[0.18em] text-slate-500">
            Workspace
          </p>

          <nav className="space-y-2">
            {navigation.map((item) => {
              const Icon = item.icon;
              const enabled = enabledRoutes.includes(item.path);

              return (
                <NavLink
                  key={item.path}
                  to={enabled ? item.path : "#"}
                  end={item.path === "/"}
                  onClick={(event) => {
                    if (!enabled) event.preventDefault();
                  }}
                  className={({ isActive }) =>
                    `group relative flex items-center gap-3 rounded-xl px-3 py-3.5 text-sm transition duration-200 ${
                      isActive && enabled
                        ? "bg-emerald-500/15 font-semibold text-emerald-400 shadow-[inset_3px_0_0_0_#34d399]"
                        : "text-slate-400 hover:bg-slate-800/70 hover:text-white"
                    } ${!enabled ? "cursor-not-allowed opacity-50" : ""}`
                  }
                >
                  <Icon size={19} />

                  <span>{item.name}</span>

                  {!enabled && (
                    <span className="ml-auto rounded-md bg-slate-800 px-2 py-1 text-[9px] text-slate-500">
                      Soon
                    </span>
                  )}
                </NavLink>
              );
            })}
          </nav>

          {/* GPU CARD */}

          <div className="mt-auto rounded-2xl border border-slate-700/70 bg-gradient-to-br from-[#101f32] to-[#0c1b2c] p-4">
            <div className="flex items-center gap-3 text-emerald-400">
              <Cpu size={24} />
              <span className="text-sm font-bold">GPU Online</span>
            </div>

            <p className="mt-3 text-xs leading-5 text-slate-400">
              NVIDIA RTX 3050 Laptop GPU
            </p>

            <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-700">
              <div className="h-full w-2/5 rounded-full bg-gradient-to-r from-emerald-400 to-teal-500" />
            </div>

            <p className="mt-3 flex items-center gap-2 text-xs text-slate-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              CUDA Available
            </p>
          </div>
        </aside>

        {/* MAIN CONTENT */}

        <main className="min-w-0 flex-1">

          {/* TOP BAR */}

          <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 bg-[#0b1424]/95 px-5 py-4 backdrop-blur-xl lg:px-8">
            <div>
              <p className="text-xs text-slate-500">
                Workspace / Overview
              </p>

              <h2 className="mt-1 text-xl font-bold text-white">
                {currentPage}
              </h2>
            </div>

            <div className="flex items-center gap-3">
              <span className="flex items-center gap-2 rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-400">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                System Operational
              </span>

              <button
                type="button"
                title="Settings"
                className="rounded-xl border border-slate-700 bg-slate-800/50 p-2.5 text-slate-400 transition hover:border-slate-600 hover:text-white"
              >
                <Settings size={18} />
              </button>
            </div>
          </header>

          {/* MOBILE NAVIGATION */}

          <div className="flex gap-2 overflow-x-auto border-b border-slate-800 bg-[#0a1425] p-3 lg:hidden">
            {navigation
              .filter((item) => enabledRoutes.includes(item.path))
              .map((item) => {
                const Icon = item.icon;

                return (
                  <NavLink
                    key={item.path}
                    to={item.path}
                    end={item.path === "/"}
                    className={({ isActive }) =>
                      `flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-xs ${
                        isActive
                          ? "bg-emerald-500/15 text-emerald-400"
                          : "text-slate-400"
                      }`
                    }
                  >
                    <Icon size={16} />
                    {item.name}
                  </NavLink>
                );
              })}
          </div>

          {/* ROUTES */}

           
          <Routes>
            <Route path="/" element={<Dashboard />} />

            <Route
              path="/segmentation"
              element={
                <div className="mx-auto max-w-[1600px] p-5 lg:p-8">
                  <ImageSegmentation />
                </div>
              }
            />

            <Route
              path="/video-segmentation"
              element={
                <div className="mx-auto max-w-[1600px] p-5 lg:p-8">
                  <VideoSegmentation />
                </div>
              }
            />

            <Route
              path="*"
              element={<Navigate to="/" replace />}
            />
          </Routes>

          {/* GLOBAL FOOTER */}

          <footer className="mt-8 border-t border-slate-800 px-5 py-6 text-center">
            <p className="text-xs text-slate-500">
              DriveVision AI · CamVid Semantic Segmentation · Research Project
            </p>

            <DevCredit />
          </footer>

        </main>
      </div>
    </div>
  );
}

// ==================== ROOT APP ====================

export default function App() {
  return (
    <BrowserRouter>
      <AppLayout />
    </BrowserRouter>
  );
}

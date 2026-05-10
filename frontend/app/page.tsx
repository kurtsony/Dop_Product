"use client";

import { useState, useEffect } from "react";
import { 
  Activity, 
  AlertCircle, 
  CheckCircle2, 
  ChevronRight, 
  Clipboard, 
  Database, 
  Dna, 
  Download, 
  Info, 
  ShieldAlert, 
  Stethoscope, 
  TrendingUp,
  FlaskConical,
  User as UserIcon,
  Search,
  LayoutDashboard,
  History as HistoryIcon,
  Bell,
  Settings,
  Calendar,
  MessageSquare,
  BookOpen,
  ArrowUpRight,
  Play
} from "lucide-react";
import { 
  Radar, 
  RadarChart, 
  PolarGrid, 
  PolarAngleAxis, 
  PolarRadiusAxis, 
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell
} from "recharts";
import { motion, AnimatePresence } from "framer-motion";
import axios from "axios";

const API_BASE = "http://localhost:8000";

export default function Dashboard() {
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState<any>(null);
  const [activeView, setActiveView] = useState("dashboard"); // dashboard, analysis, history
  const [moleculeSvg, setMoleculeSvg] = useState<string | null>(null);
  
  // Form State
  const [patientData, setPatientData] = useState({
    age: 65,
    weight: 80,
    sex: 1, 
    bmi: 24.5,
    systolic_bp: 130,
    diastolic_bp: 85,
    fasting_glucose: 95,
    diabetes_diagnosis: 0,
    hypertension_diagnosis: 1,
    prescription_count: 3
  });
  
  const [drugSmiles, setDrugSmiles] = useState("CC(=O)Oc1ccccc1C(=O)O");
  const [drugName, setDrugName] = useState("Aspirin");
  const [pgxData, setPgxData] = useState({ gene: 1, variant: 2 });
  const [historyTerms, setHistoryTerms] = useState("");

  // Fetch molecule SVG on SMILES change
  useEffect(() => {
    const fetchMolecule = async () => {
      try {
        const res = await axios.get(`${API_BASE}/molecule?smiles=${encodeURIComponent(drugSmiles)}`);
        setMoleculeSvg(res.data.svg);
      } catch (err) {
        setMoleculeSvg(null);
      }
    };
    if (drugSmiles) fetchMolecule();
  }, [drugSmiles]);

  const handlePredict = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/predict`, {
        patient: patientData,
        drug_smiles: drugSmiles,
        drug_key: drugName,
        pgx_gene_count: pgxData.gene,
        pgx_variant_count: pgxData.variant,
        history_terms: historyTerms.split(",").map(t => t.trim()).filter(t => t)
      });
      setPrediction(res.data);
      setActiveView("analysis");
    } catch (err) {
      alert("Analysis failed. Check server connection.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen p-6 gap-8 overflow-hidden">
      {/* Floating Sidebar (Reference Style) */}
      <nav className="w-20 glass-panel flex flex-col items-center py-8 gap-6 h-[calc(100vh-3rem)] sticky top-6">
        <div className="w-10 h-10 bg-blue-500 rounded-2xl flex items-center justify-center text-white mb-4 shadow-lg shadow-blue-200">
          <Activity className="w-6 h-6" />
        </div>
        
        <SidebarItem icon={<LayoutDashboard />} active={activeView === "dashboard"} onClick={() => setActiveView("dashboard")} />
        <SidebarItem icon={<Calendar />} active={false} />
        <SidebarItem icon={<MessageSquare />} active={false} />
        <SidebarItem icon={<HistoryIcon />} active={activeView === "history"} onClick={() => setActiveView("history")} />
        <SidebarItem icon={<BookOpen />} active={false} />
        
        <div className="mt-auto space-y-4">
          <SidebarItem icon={<Info />} active={false} />
          <div className="w-10 h-10 rounded-full overflow-hidden border-2 border-white">
            <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Amanda" alt="User" />
          </div>
        </div>
      </nav>

      {/* Main Container */}
      <main className="flex-1 flex flex-col gap-8 custom-scrollbar overflow-y-auto pr-4 h-[calc(100vh-3rem)]">
        {/* Header */}
        <header className="flex justify-between items-center">
          <div>
            <h1 className="text-3xl font-bold text-slate-800">Hey, Researcher! <span className="text-2xl">👋</span></h1>
            <p className="text-slate-400 font-medium">Welcome back to the Precision Pharmacovigilance Suite</p>
          </div>
          <div className="flex gap-4 items-center">
            <div className="bg-white/60 p-2 rounded-xl border border-white/80 shadow-sm flex gap-2">
              <button className="p-2 text-slate-400 hover:text-slate-600"><Bell className="w-5 h-5" /></button>
              <button className="p-2 text-slate-400 hover:text-slate-600"><Settings className="w-5 h-5" /></button>
            </div>
          </div>
        </header>

        <AnimatePresence mode="wait">
          {activeView === "dashboard" ? (
            <motion.div 
              key="dashboard"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="grid grid-cols-12 gap-8"
            >
              {/* Left Column: Form and Molecule */}
              <div className="col-span-8 space-y-8">
                {/* Stats Row */}
                <div className="grid grid-cols-3 gap-6">
                  <StatCard title="Active Protocols" value="14" change="+15%" icon={<Activity className="text-blue-500" />} />
                  <StatCard title="Target ADRs" value="30" change="Stable" icon={<Dna className="text-purple-500" />} />
                  <StatCard title="Validated Cases" value="7,860" change="+5%" icon={<CheckCircle2 className="text-emerald-500" />} />
                </div>

                {/* Input Section */}
                <div className="glass-panel p-8 space-y-8">
                  <div className="flex items-center justify-between">
                    <h2 className="text-xl font-bold text-slate-800">Patient Analysis Input</h2>
                    <span className="text-xs font-bold text-blue-500 bg-blue-50 px-3 py-1 rounded-full uppercase tracking-wider">Late Fusion Model v2</span>
                  </div>
                  
                  <div className="grid grid-cols-3 gap-6">
                    <ModernInput label="Patient Age" value={patientData.age} onChange={(v) => setPatientData({...patientData, age: v})} />
                    <ModernInput label="Weight (kg)" value={patientData.weight} onChange={(v) => setPatientData({...patientData, weight: v})} />
                    <ModernInput label="BMI" value={patientData.bmi} onChange={(v) => setPatientData({...patientData, bmi: v})} />
                  </div>

                  <div className="grid grid-cols-2 gap-8">
                    <div className="space-y-4">
                      <label className="text-sm font-bold text-slate-500 ml-1">Drug SMILES Notation</label>
                      <input 
                        className="w-full bg-slate-100/50 border border-slate-200 rounded-2xl px-5 py-4 focus:outline-none focus:ring-2 focus:ring-blue-500/20 transition-all font-mono text-sm"
                        value={drugSmiles}
                        onChange={(e) => setDrugSmiles(e.target.value)}
                        placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O"
                      />
                    </div>
                    <div className="space-y-4">
                      <label className="text-sm font-bold text-slate-500 ml-1">History Terms</label>
                      <input 
                        className="w-full bg-slate-100/50 border border-slate-200 rounded-2xl px-5 py-4 focus:outline-none focus:ring-2 focus:ring-blue-500/20 transition-all text-sm"
                        value={historyTerms}
                        onChange={(e) => setHistoryTerms(e.target.value)}
                        placeholder="Nausea, Fatigue, Rash..."
                      />
                    </div>
                  </div>

                  <div className="flex gap-4 pt-4">
                    <button 
                      onClick={handlePredict}
                      disabled={loading}
                      className="gradient-button flex items-center justify-center gap-3 flex-1 py-4 font-bold"
                    >
                      {loading ? "Processing..." : "Generate Risk Assessment"}
                      <ArrowUpRight className="w-5 h-5" />
                    </button>
                    <button className="bg-slate-100 text-slate-600 px-8 py-4 rounded-2xl font-bold hover:bg-slate-200 transition-all">
                      Load Preset
                    </button>
                  </div>
                </div>
              </div>

              {/* Right Column: Molecule Viewer & Support */}
              <div className="col-span-4 space-y-8">
                {/* Molecule Card */}
                <div className="glass-panel p-8 bg-gradient-to-br from-blue-500 to-indigo-600 text-white min-h-[400px] flex flex-col items-center justify-center text-center relative overflow-hidden">
                  <div className="absolute top-0 right-0 w-32 h-32 bg-white/10 rounded-full blur-3xl -mr-10 -mt-10" />
                  
                  {moleculeSvg ? (
                    <div className="bg-white/10 p-6 rounded-4xl backdrop-blur-md border border-white/20 w-full mb-6">
                      <div className="w-full h-full flex items-center justify-center invert opacity-90" dangerouslySetInnerHTML={{ __html: moleculeSvg }} />
                    </div>
                  ) : (
                    <div className="w-20 h-20 bg-white/10 rounded-full flex items-center justify-center mb-6">
                      <FlaskConical className="w-10 h-10" />
                    </div>
                  )}
                  
                  <h3 className="text-2xl font-bold mb-2">{drugName}</h3>
                  <p className="text-blue-100 text-sm mb-6 max-w-[200px]">Molecular Graph representation generated via GNN Encoder</p>
                  <button className="w-full bg-white/20 hover:bg-white/30 backdrop-blur-md py-3 rounded-2xl font-bold transition-all">
                    View Descriptors
                  </button>
                </div>

                {/* Info Card */}
                <div className="glass-card-white p-8">
                  <h3 className="font-bold text-slate-800 mb-4">Clinical Guidelines</h3>
                  <div className="space-y-4">
                    <GuideItem text="Late-Fusion Cross-Modal Attention" checked />
                    <GuideItem text="MC Dropout (20 samples)" checked />
                    <GuideItem text="PGx Tree-MLP Verification" checked />
                  </div>
                </div>
              </div>
            </motion.div>
          ) : activeView === "analysis" ? (
            <motion.div 
              key="analysis"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 1.05 }}
              className="space-y-8"
            >
              {/* Back Button */}
              <button onClick={() => setActiveView("dashboard")} className="flex items-center gap-2 text-slate-400 hover:text-slate-600 font-bold transition-all">
                <ChevronRight className="w-5 h-5 rotate-180" /> Back to Dashboard
              </button>

              {/* Main Analysis View */}
              <div className="grid grid-cols-12 gap-8">
                <div className="col-span-8 space-y-8">
                  {/* Radar Chart Panel */}
                  <div className="glass-panel p-8">
                    <h3 className="text-lg font-bold text-slate-800 mb-8 flex items-center justify-between">
                      ADR Risk Profile
                      <span className="text-xs bg-slate-100 px-3 py-1 rounded-full text-slate-500">Top 8 targets</span>
                    </h3>
                    <div className="h-[400px]">
                      <ResponsiveContainer width="100%" height="100%">
                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={getRadarData(prediction)}>
                          <PolarGrid stroke="#e2e8f0" />
                          <PolarAngleAxis dataKey="subject" tick={{ fill: '#64748b', fontSize: 11, fontWeight: 600 }} />
                          <Radar name="Risk" dataKey="A" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.15} />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Distribution Panel */}
                  <div className="glass-panel p-8">
                    <h3 className="text-lg font-bold text-slate-800 mb-8">Detailed Probability Distribution</h3>
                    <div className="h-[400px]">
                       <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={getBarData(prediction)} layout="vertical" margin={{ left: 100 }}>
                          <XAxis type="number" hide domain={[0, 1]} />
                          <YAxis type="category" dataKey="name" stroke="#64748b" fontSize={12} width={120} axisLine={false} tickLine={false} />
                          <Bar dataKey="prob" radius={[0, 8, 8, 0]} barSize={24}>
                            {getBarData(prediction).map((entry: any, index: number) => (
                              <Cell key={`cell-${index}`} fill={entry.prob > 0.4 ? '#ef4444' : '#3b82f6'} fillOpacity={0.8} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                {/* Right Summary Column */}
                <div className="col-span-4 space-y-8">
                   <div className="glass-panel p-8 bg-blue-50 border-blue-100 relative overflow-hidden">
                    <div className="relative z-10">
                      <h3 className="text-blue-900 font-bold mb-1">Seriousness Risk</h3>
                      <div className="text-4xl font-black text-blue-600 mb-6">{(prediction.seriousness_prob * 100).toFixed(1)}%</div>
                      <div className="w-full h-3 bg-white rounded-full overflow-hidden mb-4">
                        <div className="h-full bg-blue-500 rounded-full shimmer-effect" style={{ width: `${prediction.seriousness_prob * 100}%` }} />
                      </div>
                      <p className="text-xs text-blue-500 font-bold uppercase tracking-widest">Confidence Index: High</p>
                    </div>
                  </div>

                  <div className="glass-panel p-8 flex flex-col h-[524px]">
                    <h3 className="font-bold text-slate-800 mb-6 flex items-center gap-2">
                      <Clipboard className="w-5 h-5 text-blue-500" /> Clinical Assessment
                    </h3>
                    <div className="flex-1 bg-slate-50 rounded-3xl p-6 overflow-y-auto custom-scrollbar text-sm text-slate-600 leading-relaxed font-medium">
                      {prediction.report.split('\n').map((line: string, i: number) => (
                        <p key={i} className={line.startsWith('---') ? 'my-4 border-t border-slate-200' : 'mb-2'}>{line}</p>
                      ))}
                    </div>
                    <button className="gradient-button w-full mt-6 flex items-center justify-center gap-2">
                      <Download className="w-4 h-4" /> Export Protocol
                    </button>
                  </div>
                </div>
              </div>
            </motion.div>
          ) : (
            <motion.div 
              key="history"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="glass-panel p-10 min-h-[600px] flex flex-col items-center justify-center text-center"
            >
              <div className="w-20 h-20 bg-slate-100 rounded-full flex items-center justify-center mb-6 text-slate-300">
                <HistoryIcon className="w-10 h-10" />
              </div>
              <h2 className="text-2xl font-bold text-slate-800 mb-2">Analysis History</h2>
              <p className="text-slate-400 max-w-sm mb-8">View and download recordings of your previous patient analysis sessions.</p>
              
              <div className="w-full max-w-2xl space-y-4">
                <HistoryRow name="Patient #4920 — Aspirin" date="24 Aug" duration="45min" />
                <HistoryRow name="Patient #1102 — Warfarin" date="22 Aug" duration="1h 7min" />
                <HistoryRow name="Patient #0934 — Lisinopril" date="20 Aug" duration="58min" />
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

// Sub-components
function SidebarItem({ icon, active, onClick }: { icon: any, active: boolean, onClick?: () => void }) {
  return (
    <button onClick={onClick} className={`glass-nav-item ${active ? 'glass-nav-item-active' : 'glass-nav-item-inactive'}`}>
      {icon}
    </button>
  );
}

function StatCard({ title, value, change, icon }: { title: string, value: string, change: string, icon: any }) {
  return (
    <div className="glass-card-white p-6">
      <div className="flex justify-between items-start mb-4">
        <div className="p-3 bg-slate-50 rounded-2xl">{icon}</div>
        <span className={`text-xs font-bold px-2 py-1 rounded-lg ${change.startsWith('+') ? 'bg-emerald-50 text-emerald-500' : 'bg-slate-50 text-slate-500'}`}>{change}</span>
      </div>
      <div className="text-2xl font-black text-slate-800">{value}</div>
      <div className="text-xs text-slate-400 font-bold mt-1 uppercase tracking-wider">{title}</div>
    </div>
  );
}

function ModernInput({ label, value, onChange }: { label: string, value: any, onChange: (v: any) => void }) {
  return (
    <div className="space-y-2">
      <label className="text-sm font-bold text-slate-500 ml-1">{label}</label>
      <input 
        type="number"
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full bg-slate-100/50 border border-slate-200 rounded-2xl px-5 py-4 focus:outline-none focus:ring-2 focus:ring-blue-500/20 transition-all font-semibold"
      />
    </div>
  );
}

function GuideItem({ text, checked }: { text: string, checked?: boolean }) {
  return (
    <div className="flex items-center gap-3 text-sm font-semibold text-slate-600">
      <div className={`w-5 h-5 rounded-full flex items-center justify-center ${checked ? 'bg-blue-100 text-blue-500' : 'bg-slate-100'}`}>
        <CheckCircle2 className="w-3.5 h-3.5" />
      </div>
      {text}
    </div>
  );
}

function HistoryRow({ name, date, duration }: { name: string, date: string, duration: string }) {
  return (
    <div className="flex items-center gap-6 p-4 hover:bg-slate-50 rounded-2xl transition-all border border-transparent hover:border-slate-100 group">
      <div className="w-10 h-10 bg-slate-100 rounded-xl flex items-center justify-center group-hover:bg-blue-500 group-hover:text-white transition-all">
        <Play className="w-4 h-4" />
      </div>
      <div className="flex-1 text-left">
        <div className="font-bold text-slate-800">{name}</div>
        <div className="text-xs text-slate-400 font-semibold">{date} • {duration}</div>
      </div>
      <div className="flex items-center gap-4">
        <button className="p-2 text-slate-300 hover:text-blue-500"><Download className="w-4 h-4" /></button>
        <button className="p-2 text-slate-300 hover:text-slate-500"><ChevronRight className="w-4 h-4" /></button>
      </div>
    </div>
  );
}

// Helpers
function getRadarData(pred: any) {
  if (!pred) return [];
  return Object.entries(pred.adr_probabilities)
    .sort((a: any, b: any) => b[1] - a[1])
    .slice(0, 8)
    .map(([name, prob]: any) => ({
      subject: name.replace(/_/g, " "),
      A: prob * 100,
      fullMark: 100,
    }));
}

function getBarData(pred: any) {
  if (!pred) return [];
  return Object.entries(pred.adr_probabilities)
    .sort((a: any, b: any) => b[1] - a[1])
    .slice(0, 10)
    .map(([name, prob]: any) => ({
      name: name.replace(/_/g, " "),
      prob: prob,
    }));
}

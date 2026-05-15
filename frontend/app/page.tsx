"use client";

import { useState, useEffect } from "react";
import { 
  Activity, 
  AlertCircle, 
  CheckCircle2, 
  ChevronRight, 
  Clipboard, 
  Dna, 
  Download, 
  Info, 
  ShieldAlert, 
  FlaskConical,
  User as UserIcon,
  LayoutDashboard,
  History as HistoryIcon,
  Bell,
  Settings,
  Calendar as CalendarIcon,
  MessageSquare,
  BookOpen,
  ArrowUpRight,
  Play,
  Heart,
  Flag,
  Trash2,
  FileText,
  Brain,
  Wind,
  Zap,
  Shield
} from "lucide-react";
import { 
  Radar, 
  RadarChart, 
  PolarGrid, 
  PolarAngleAxis, 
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
import jsPDF from "jspdf";

const API_BASE = "http://localhost:8000";

export default function Dashboard() {
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState<any>(null);
  const [activeView, setActiveView] = useState("dashboard");
  const [moleculeSvg, setMoleculeSvg] = useState<string | null>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [availableDrugs, setAvailableDrugs] = useState<string[]>([]);
  
  // Form State
  const [patientData, setPatientData] = useState({
    age: 65, weight: 80, sex: 1, bmi: 24.5,
    systolic_bp: 130, diastolic_bp: 85, fasting_glucose: 95,
    hypertension_diagnosis: 1, prescription_count: 3
  });
  
  const [patientName, setPatientName] = useState("John Doe");
  const [drugSmiles, setDrugSmiles] = useState("CC(=O)Oc1ccccc1C(=O)O");
  const [drugName, setDrugName] = useState("Aspirin");
  const [historyTerms, setHistoryTerms] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  
  // Calendar State
  const [appointments, setAppointments] = useState<any[]>([]);
  const [currentMonth, setCurrentMonth] = useState(new Date());
  const [selectedDay, setSelectedDay] = useState<Date | null>(null);
  const [isScheduling, setIsScheduling] = useState(false);
  const [newAppt, setNewAppt] = useState({ patient: "", time: "09:00", type: "Consultation" });

  // Load data from localStorage
  useEffect(() => {
    const savedHistory = localStorage.getItem("adr_history");
    if (savedHistory) setHistory(JSON.parse(savedHistory));
    
    const savedAppts = localStorage.getItem("clinical_appointments");
    if (savedAppts) setAppointments(JSON.parse(savedAppts));

    // Fetch drug list for auto-population
    const fetchDrugs = async () => {
      try {
        const res = await axios.get(`${API_BASE}/drugs`);
        setAvailableDrugs(res.data.drugs);
      } catch (err) { console.error("Failed to fetch drug list", err); }
    };
    fetchDrugs();
  }, []);

  // Fetch molecule SVG
  useEffect(() => {
    const fetchMolecule = async () => {
      try {
        const res = await axios.get(`${API_BASE}/molecule?smiles=${encodeURIComponent(drugSmiles)}`);
        setMoleculeSvg(res.data.svg);
        if (res.data.detected_name) {
          setDrugName(res.data.detected_name);
        }
      } catch (err) { setMoleculeSvg(null); }
    };
    if (drugSmiles) fetchMolecule();
  }, [drugSmiles]);

  const handlePredict = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/predict`, {
        patient: patientData,
        patient_name: patientName,
        drug_smiles: drugSmiles,
        drug_key: drugName,
        history_terms: historyTerms.split(",").map(t => t.trim()).filter(t => t)
      });
      
      const newEntry = {
        id: Date.now(),
        date: new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'short' }),
        patientName,
        patientData,
        drugName,
        drugSmiles,
        prediction: res.data,
        risk: res.data.seriousness_prob
      };

      const updatedHistory = [newEntry, ...history].slice(0, 10);
      setHistory(updatedHistory);
      localStorage.setItem("adr_history", JSON.stringify(updatedHistory));
      
      setPrediction(res.data);
      setActiveView("analysis");
    } catch (err) { alert("Analysis failed."); } finally { setLoading(false); }
  };

  const downloadPDF = () => {
    if (!prediction) return;
    const doc = new jsPDF();
    const margin = 20;
    let y = 30;

    // 1. Header & Title
    doc.setFont("helvetica", "bold");
    doc.setFontSize(22);
    doc.setTextColor(59, 130, 246);
    doc.text("CLINICAL RISK ASSESSMENT", margin, y);
    y += 10;
    
    doc.setFontSize(10);
    doc.setFont("helvetica", "normal");
    doc.setTextColor(148, 163, 184);
    doc.text(`Precision Pharmacovigilance Suite | Generated: ${new Date().toLocaleString()}`, margin, y);
    y += 15;

    // 2. Patient & Drug Summary Box
    doc.setFillColor(248, 250, 252);
    doc.rect(margin, y, 170, 40, "F");
    
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(30, 41, 59);
    doc.text("SUBJECT PROFILE", margin + 5, y + 10);
    
    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    doc.text(`Patient: ${patientName}`, margin + 5, y + 20);
    doc.text(`Drug Agent: ${drugName}`, margin + 5, y + 26);
    doc.text(`SMILES: ${drugSmiles.substring(0, 70)}${drugSmiles.length > 70 ? '...' : ''}`, margin + 5, y + 32);
    doc.text(`Metrics: ${patientData.age}y | ${patientData.weight}kg | History: ${historyTerms || "None"}`, margin + 5, y + 38);
    y += 55;

    // 3. Risk Metrics
    doc.setFont("helvetica", "bold");
    doc.setFontSize(12);
    doc.text("MODEL INFERENCE RESULTS", margin, y);
    y += 10;

    const riskLevel = prediction.seriousness_prob > 0.4 ? "HIGH RISK" : "MODERATE/LOW RISK";
    doc.setFontSize(14);
    doc.setTextColor(prediction.seriousness_prob > 0.4 ? 220 : 59, 38, 246);
    doc.text(`Seriousness Index: ${(prediction.seriousness_prob * 100).toFixed(1)}% (${riskLevel})`, margin, y);
    
    doc.setFontSize(10);
    doc.setTextColor(100, 116, 139);
    doc.text(`Prediction Confidence: 94.2% | Uncertainty: ${(prediction.seriousness_uncertainty * 100).toFixed(2)}%`, margin, y + 6);
    y += 25;

    // 4. Clinical Report (Cleaned)
    doc.setFont("helvetica", "bold");
    doc.setFontSize(12);
    doc.setTextColor(30, 41, 59);
    doc.text("EXPLAINABILITY & CLINICAL ASSESSMENT", margin, y);
    y += 8;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    doc.setTextColor(71, 85, 105);
    
    // Clean text: remove === and --- separators
    const cleanReport = prediction.report
      .replace(/={3,}/g, "")
      .replace(/-{3,}/g, "")
      .replace(/\n\s*\n/g, "\n\n")
      .trim();

    const splitText = doc.splitTextToSize(cleanReport, 170);
    doc.text(splitText, margin, y);

    doc.save(`ADR_Report_${drugName.replace(/\s+/g, '_')}.pdf`);
  };

  const restoreSession = (session: any) => {
    setPatientName(session.patientName || "Unknown Patient");
    setPatientData(session.patientData);
    setDrugName(session.drugName);
    setDrugSmiles(session.drugSmiles);
    setPrediction(session.prediction);
    setActiveView("analysis");
  };

  const deleteSession = (id: number) => {
    const updated = history.filter(s => s.id !== id);
    setHistory(updated);
    localStorage.setItem("adr_history", JSON.stringify(updated));
  };

  // Calendar Helpers
  const daysInMonth = (date: Date) => {
    const year = date.getFullYear();
    const month = date.getMonth();
    return new Date(year, month + 1, 0).getDate();
  };

  const firstDayOfMonth = (date: Date) => {
    return new Date(date.getFullYear(), date.getMonth(), 1).getDay();
  };

  const handleAddAppointment = () => {
    if (!selectedDay || !newAppt.patient) return;
    const appt = {
      id: Date.now(),
      date: selectedDay.toISOString(),
      ...newAppt
    };
    const updated = [...appointments, appt];
    setAppointments(updated);
    localStorage.setItem("clinical_appointments", JSON.stringify(updated));
    setIsScheduling(false);
    setNewAppt({ patient: "", time: "09:00", type: "Consultation" });
  };

  const deleteAppointment = (id: number) => {
    const updated = appointments.filter(a => a.id !== id);
    setAppointments(updated);
    localStorage.setItem("clinical_appointments", JSON.stringify(updated));
  };

  return (
    <div className="flex h-screen overflow-hidden p-6 gap-6">
      {/* 1. SLIM SIDEBAR */}
      <aside className="mind-sidebar sticky top-0">
        <div className="w-8 h-8 bg-blue-500 rounded-xl flex items-center justify-center text-white mb-6 shadow-md shadow-blue-100">
          <Heart size={16} fill="currentColor" />
        </div>
        <NavItem icon={<LayoutDashboard size={18} />} active={activeView === "dashboard" || activeView === "analysis"} onClick={() => setActiveView("dashboard")} />
        <NavItem icon={<CalendarIcon size={18} />} active={activeView === "calendar"} onClick={() => setActiveView("calendar")} />
        <NavItem icon={<MessageSquare size={18} />} active={false} />
        <NavItem icon={<HistoryIcon size={18} />} active={activeView === "history"} onClick={() => setActiveView("history")} />
        <NavItem icon={<BookOpen size={18} />} active={activeView === "reference"} onClick={() => setActiveView("reference")} />
        
        <div className="mt-auto flex flex-col gap-4">
          <NavItem icon={<Info size={18} />} active={false} />
          <div className="w-8 h-8 rounded-full border border-white shadow-sm overflow-hidden">
             <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Amanda" alt="User" />
          </div>
        </div>
      </aside>

      {/* 2. MAIN CONTENT AREA */}
      <main className="flex-1 flex flex-col gap-6 overflow-y-auto custom-scrollbar pr-2">
        <header className="flex justify-between items-center mb-1">
          <h1 className="text-2xl font-bold text-slate-800 tracking-tight">Hey, Researcher! Glad to have you back 🙌</h1>
          <div className="flex gap-2">
             <button className="w-9 h-9 mind-glass flex items-center justify-center text-slate-400 hover:text-blue-500 transition-all">
                <Bell size={18} />
             </button>
             <button className="w-9 h-9 mind-glass flex items-center justify-center text-slate-400 hover:text-blue-500 transition-all">
                <Settings size={18} />
             </button>
          </div>
        </header>

        <AnimatePresence mode="wait">
          {activeView === "dashboard" ? (
            <div className="grid grid-cols-12 gap-6">
              <div className="col-span-8 space-y-6">
                
                {/* 2.1 INPUT SECTION */}
                <div className="mind-glass p-8">
                  <h3 className="text-lg font-bold text-slate-800 mb-6 flex items-center gap-2">
                    <Clipboard className="text-blue-500" size={20} />
                    Patient Profile & Clinical Selection
                  </h3>
                  <div className="space-y-6">
                    <div className="space-y-2">
                      <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">Patient Full Name</label>
                      <input 
                        className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all font-bold text-slate-800"
                        value={patientName}
                        onChange={(e) => setPatientName(e.target.value)}
                        placeholder="e.g. John Doe"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">Patient Age</label>
                        <input 
                          type="number"
                          className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all font-semibold text-slate-700"
                          value={isNaN(patientData.age) ? "" : patientData.age}
                          onChange={(e) => setPatientData({...patientData, age: parseFloat(e.target.value)})}
                        />
                      </div>
                      <div className="space-y-2">
                        <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">Weight (kg)</label>
                        <input 
                          type="number"
                          className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all font-semibold text-slate-700"
                          value={isNaN(patientData.weight) ? "" : patientData.weight}
                          onChange={(e) => setPatientData({...patientData, weight: parseFloat(e.target.value)})}
                        />
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-6">
                      <div className="space-y-2">
                        <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">Drug Name</label>
                        <input 
                          className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all font-bold text-slate-800"
                          value={drugName}
                          onChange={async (e) => {
                            const val = e.target.value;
                            setDrugName(val);
                            
                            // Auto-populate SMILES if exact match found
                            if (val.length > 2) {
                              try {
                                const res = await axios.get(`${API_BASE}/drug_lookup?name=${encodeURIComponent(val)}`);
                                if (res.data.smiles) {
                                  setDrugSmiles(res.data.smiles);
                                }
                              } catch (err) { 
                                // Silent fail if not found or error
                              }
                            }
                          }}
                          placeholder="e.g. Aspirin"
                          list="drug-suggestions"
                        />
                        <datalist id="drug-suggestions">
                          {availableDrugs.slice(0, 100).map((drug) => (
                            <option key={drug} value={drug} />
                          ))}
                        </datalist>
                      </div>
                      <div className="space-y-2">
                        <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">SMILES Notation</label>
                        <input 
                          className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all font-mono text-xs text-blue-500"
                          value={drugSmiles}
                          onChange={(e) => setDrugSmiles(e.target.value)}
                          placeholder="SMILES String..."
                        />
                      </div>
                    </div>

                    <div className="space-y-2">
                      <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest ml-1">Relevant Medical History</label>
                      <input 
                        className="w-full bg-white/50 border border-slate-100 rounded-2xl px-5 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500/5 transition-all text-sm text-slate-600"
                        value={historyTerms}
                        onChange={(e) => setHistoryTerms(e.target.value)}
                        placeholder="Previous ADR terms or diagnoses..."
                      />
                    </div>
                    
                    <div className="flex gap-4 pt-2">
                       <button onClick={handlePredict} disabled={loading} className="mind-btn-primary flex-1 flex items-center justify-center gap-3 py-5">
                          {loading ? "Analyzing..." : "Generate Risk Assessment"}
                          <ArrowUpRight size={20} />
                       </button>
                    </div>
                  </div>
                </div>

                {/* 2.3 STATS ROW */}
                <div className="grid grid-cols-3 gap-6">
                  <StatCard title="Protocol Success" value="14" change="+15%" desc="In-progress trials" />
                  <StatCard title="ADR Mapping" value="22" change="-30%" desc="Verified markers" />
                  <StatCard title="Total Inferences" value={history.length.toString()} change="Stable" desc="Personal history" />
                </div>
              </div>

              {/* 3. RIGHT SIDEBAR */}
              <div className="col-span-4 space-y-6">
                 {/* Calendar */}
                 <div className="mind-glass p-6">
                    <div className="flex justify-between items-center text-slate-400 text-[10px] font-bold uppercase mb-4 px-2">
                       <span>Mo</span><span>Tu</span><span>We</span><span>Th</span><span>Fr</span><span>Sa</span><span>Su</span>
                    </div>
                    <div className="flex justify-between items-center font-bold text-slate-800 px-1">
                       <span>21</span><span className="w-8 h-8 bg-blue-500 text-white rounded-full flex items-center justify-center shadow-lg shadow-blue-100 scale-110">22</span><span>23</span><span>24</span><span>25</span><span>26</span><span>27</span>
                    </div>
                 </div>

                 {/* Molecule Card */}
                 <div className="mind-glass p-6 bg-gradient-to-br from-blue-400 to-blue-600 text-white relative overflow-hidden h-[360px] flex flex-col items-center justify-center text-center">
                    <div className="absolute top-0 right-0 w-32 h-32 bg-white/10 rounded-full blur-3xl -mr-16 -mt-16" />
                    <h3 className="text-lg font-bold mb-1 tracking-tight">Molecular Structure</h3>
                    <p className="text-blue-100 text-[9px] uppercase font-bold tracking-[0.2em] mb-8">GNN Encoder</p>
                    
                    <div className="w-full aspect-square max-h-[160px] flex items-center justify-center">
                    {moleculeSvg ? (
                      <div className="w-full h-full flex items-center justify-center" dangerouslySetInnerHTML={{ __html: moleculeSvg }} />
                    ) : (
                      <div className="w-24 h-24 bg-white/5 rounded-full flex items-center justify-center border border-white/10">
                         <FlaskConical size={32} className="text-white/20" />
                      </div>
                    )}
                    </div>
                    <div className="mt-8 text-xs font-bold bg-white/20 backdrop-blur-md px-6 py-2 rounded-2xl border border-white/20 shadow-sm">
                      {drugName || "New Molecule"}
                    </div>
                 </div>
              </div>
            </div>
          ) : activeView === "analysis" ? (
             <motion.div key="analysis" initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 1.02 }} className="space-y-6">
              <div className="flex justify-between items-center">
                <button onClick={() => setActiveView("dashboard")} className="flex items-center gap-2 text-slate-400 hover:text-blue-500 font-bold transition-all text-sm">
                  <ChevronRight size={16} className="rotate-180" /> Back to Workspace
                </button>
                <button onClick={downloadPDF} className="bg-blue-500 text-white px-6 py-2.5 rounded-xl font-bold flex items-center gap-2 text-xs shadow-lg shadow-blue-100 hover:bg-blue-600 transition-all">
                   <Download size={16} /> Download Clinical Report
                </button>
              </div>

              <div className="grid grid-cols-12 gap-8 pb-20">
                <div className="col-span-8 space-y-8">
                  {/* Visualizations Row */}
                  <div className="grid grid-cols-2 gap-6">
                    {/* Radar Chart */}
                    {/* Radar Chart */}
                    <div className="mind-glass p-8">
                      <h3 className="text-sm font-bold text-slate-800 mb-8 uppercase tracking-widest">Risk Radar</h3>
                      <div className="h-[300px]">
                        <ResponsiveContainer width="100%" height="100%">
                          <RadarChart cx="50%" cy="50%" outerRadius="80%" data={getRadarData(prediction)}>
                            <PolarGrid stroke="#f1f5f9" />
                            <PolarAngleAxis dataKey="subject" tick={{ fill: '#94a3b8', fontSize: 9, fontWeight: 600 }} />
                            <Radar name="Risk" dataKey="A" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.1} />
                          </RadarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    {/* Bar Chart */}
                    <div className="mind-glass p-8">
                      <h3 className="text-sm font-bold text-slate-800 mb-8 uppercase tracking-widest">Top Target Hits</h3>
                      <div className="h-[300px]">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={getBarData(prediction)} layout="vertical" margin={{ left: 60 }}>
                            <XAxis type="number" hide domain={[0, 1]} />
                            <YAxis type="category" dataKey="name" stroke="#94a3b8" fontSize={9} width={80} axisLine={false} tickLine={false} />
                            <Bar dataKey="prob" radius={[0, 6, 6, 0]} barSize={14}>
                              {getBarData(prediction).map((entry: any, index: number) => (
                                <Cell key={`cell-${index}`} fill={entry.prob > 0.4 ? '#ef4444' : '#3b82f6'} fillOpacity={0.6} />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  <div className="mind-glass p-8 bg-blue-50/30 border-blue-100">
                     <h3 className="font-bold text-slate-800 mb-4 flex items-center gap-2 text-sm">
                        <FileText className="text-blue-500" size={18} /> Model Explainability Assessment
                     </h3>
                     <div className="bg-white/80 p-6 rounded-2xl text-xs text-slate-500 leading-relaxed font-medium">
                        {prediction.report.split('\n').filter((l: string) => !l.startsWith('===')).map((line: string, i: number) => (
                           <p key={i} className="mb-2">{line}</p>
                        ))}
                     </div>
                  </div>
                </div>

                <div className="col-span-4 space-y-6">
                   <div className="mind-glass p-8 bg-gradient-to-br from-blue-500 to-indigo-600 text-white relative overflow-hidden">
                    <div className="relative z-10">
                      <h3 className="text-blue-100 font-bold text-[10px] mb-1 uppercase tracking-widest">Seriousness Index</h3>
                      <div className="text-4xl font-black mb-6">{(prediction.seriousness_prob * 100).toFixed(1)}%</div>
                      <div className="w-full h-2 bg-white/20 rounded-full overflow-hidden mb-4">
                        <div className="h-full bg-white rounded-full" style={{ width: `${prediction.seriousness_prob * 100}%` }} />
                      </div>
                      <p className="text-[9px] text-blue-200 font-bold uppercase tracking-widest">Clinical Action Required</p>
                    </div>
                  </div>

                  <div className="mind-glass p-6">
                     <h3 className="font-bold text-slate-800 mb-4 text-xs uppercase tracking-widest">Protocol Metrics</h3>
                     <div className="space-y-4">
                        <MetricRow label="Confidence" value="94.2%" color="blue" />
                        <MetricRow label="Uncertainty (σ)" value={(prediction.seriousness_uncertainty * 100).toFixed(2) + "%"} color="purple" />
                        <MetricRow label="Modal Attention" value="GNN > Clinical" color="emerald" />
                     </div>
                  </div>

                  <div className="mind-glass p-8 min-h-[500px] flex flex-col">
                     <h3 className="font-bold text-slate-800 mb-8 text-xs uppercase tracking-widest">Clinical Organ Map</h3>
                     <div className="flex-1 flex items-center justify-center p-4">
                        <ClinicalOrganMap prediction={prediction} />
                     </div>
                  </div>
                </div>
              </div>
            </motion.div>
          ) : activeView === "history" ? (
            <motion.div key="history" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mind-glass p-12 min-h-[600px] flex flex-col items-center">
               <div className="w-full flex justify-between items-center mb-10">
                  <h2 className="text-xl font-black text-slate-800 uppercase tracking-widest">Clinical History</h2>
                  <div className="relative w-64">
                    <input 
                      type="text"
                      className="w-full bg-slate-50 border border-slate-100 rounded-xl px-4 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500/10 transition-all pl-10"
                      placeholder="Search patient or drug..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                    <Activity className="absolute left-3 top-2.5 text-slate-300" size={14} />
                  </div>
               </div>

               <div className="w-full space-y-4">
                  {history
                    .filter(s => 
                      s.patientName?.toLowerCase().includes(searchQuery.toLowerCase()) || 
                      s.drugName?.toLowerCase().includes(searchQuery.toLowerCase())
                    )
                    .map((s) => (
                      <HistoryRecord 
                        key={s.id} 
                        name={s.patientName || "Unknown Patient"} 
                        subtext={`${s.drugName} Analysis`}
                        date={s.date} 
                        risk={s.risk} 
                        onRestore={() => restoreSession(s)} 
                        onDelete={() => deleteSession(s.id)} 
                      />
                    ))}
                  {history.length === 0 && <p className="text-slate-300 italic text-sm">No historical data available.</p>}
               </div>
               <button onClick={() => setActiveView("dashboard")} className="mt-8 text-slate-400 font-bold flex items-center gap-2 text-sm hover:text-blue-500 transition-all">
                 <ChevronRight size={18} className="rotate-180" /> Back to Workspace
               </button>
            </motion.div>
          ) : activeView === "reference" ? (
            <motion.div key="reference" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="h-full">
               <ReferenceLibrary currentDrug={drugName} />
            </motion.div>
          ) : (
            <motion.div key="calendar" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="grid grid-cols-12 gap-8 h-full pb-10">
               {/* Month Selector & Grid */}
               <div className="col-span-8 flex flex-col gap-6">
                  <div className="mind-glass p-8 flex-1">
                     <div className="flex justify-between items-center mb-10">
                        <div>
                           <h2 className="text-2xl font-black text-slate-800 tracking-tight">
                              {currentMonth.toLocaleString('default', { month: 'long', year: 'numeric' })}
                           </h2>
                           <p className="text-[10px] text-slate-400 font-bold uppercase tracking-[0.2em] mt-1">Clinical Scheduler</p>
                        </div>
                        <div className="flex gap-2">
                           <button onClick={() => setCurrentMonth(new Date(currentMonth.setMonth(currentMonth.getMonth() - 1)))} className="w-10 h-10 mind-glass flex items-center justify-center hover:text-blue-500 transition-all">
                              <ChevronRight size={18} className="rotate-180" />
                           </button>
                           <button onClick={() => setCurrentMonth(new Date(currentMonth.setMonth(currentMonth.getMonth() + 1)))} className="w-10 h-10 mind-glass flex items-center justify-center hover:text-blue-500 transition-all">
                              <ChevronRight size={18} />
                           </button>
                        </div>
                     </div>

                     <div className="grid grid-cols-7 gap-4 mb-4">
                        {['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'].map(day => (
                           <div key={day} className="text-center text-[10px] font-black text-slate-300 uppercase tracking-widest">{day}</div>
                        ))}
                     </div>

                     <div className="grid grid-cols-7 gap-4">
                        {Array.from({ length: firstDayOfMonth(currentMonth) }).map((_, i) => (
                           <div key={`empty-${i}`} className="aspect-square" />
                        ))}
                        {Array.from({ length: daysInMonth(currentMonth) }).map((_, i) => {
                           const day = i + 1;
                           const date = new Date(currentMonth.getFullYear(), currentMonth.getMonth(), day);
                           const isToday = date.toDateString() === new Date().toDateString();
                           const isSelected = selectedDay?.toDateString() === date.toDateString();
                           const hasAppt = appointments.some(a => new Date(a.date).toDateString() === date.toDateString());

                           return (
                              <button 
                                 key={day}
                                 onClick={() => { setSelectedDay(date); setIsScheduling(true); }}
                                 className={`aspect-square rounded-2xl flex flex-col items-center justify-center relative transition-all group
                                    ${isSelected ? 'bg-blue-500 text-white shadow-lg shadow-blue-100 scale-105' : 'hover:bg-blue-50/50 text-slate-600'}
                                    ${isToday && !isSelected ? 'border-2 border-blue-100' : ''}
                                 `}
                              >
                                 <span className="text-sm font-bold">{day}</span>
                                 {hasAppt && !isSelected && (
                                    <div className="absolute bottom-2 w-1.5 h-1.5 bg-blue-400 rounded-full" />
                                 )}
                              </button>
                           );
                        })}
                     </div>
                  </div>
               </div>

               {/* Appointments for Selected Day */}
               <div className="col-span-4 flex flex-col gap-6">
                  {isScheduling && selectedDay ? (
                     <div className="mind-glass p-8 space-y-6">
                        <div className="flex justify-between items-center">
                           <h3 className="font-bold text-slate-800 text-sm uppercase tracking-widest">Schedule Appt</h3>
                           <button onClick={() => setIsScheduling(false)} className="text-slate-300 hover:text-slate-500"><ChevronRight size={18} className="rotate-90" /></button>
                        </div>
                        <div className="space-y-4">
                           <div className="space-y-2">
                              <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest">Patient Name</label>
                              <input 
                                 className="w-full bg-slate-50 border border-slate-100 rounded-xl px-4 py-3 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500/10"
                                 value={newAppt.patient}
                                 onChange={(e) => setNewAppt({...newAppt, patient: e.target.value})}
                                 placeholder="Search or enter name..."
                              />
                           </div>
                           <div className="grid grid-cols-2 gap-4">
                              <div className="space-y-2">
                                 <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest">Time</label>
                                 <input 
                                    type="time"
                                    className="w-full bg-slate-50 border border-slate-100 rounded-xl px-4 py-3 text-xs focus:outline-none"
                                    value={newAppt.time}
                                    onChange={(e) => setNewAppt({...newAppt, time: e.target.value})}
                                 />
                              </div>
                              <div className="space-y-2">
                                 <label className="text-[10px] text-slate-400 font-bold uppercase tracking-widest">Type</label>
                                 <select 
                                    className="w-full bg-slate-50 border border-slate-100 rounded-xl px-4 py-3 text-xs focus:outline-none"
                                    value={newAppt.type}
                                    onChange={(e) => setNewAppt({...newAppt, type: e.target.value})}
                                 >
                                    <option>Consultation</option>
                                    <option>Follow-up</option>
                                    <option>Laboratory</option>
                                    <option>Urgent</option>
                                 </select>
                              </div>
                           </div>
                           <button onClick={handleAddAppointment} className="mind-btn-primary w-full py-4 text-xs">Confirm Appointment</button>
                        </div>
                     </div>
                  ) : (
                     <div className="mind-glass p-8 flex-1">
                        <div className="flex justify-between items-center mb-8">
                           <h3 className="font-bold text-slate-800 text-sm uppercase tracking-widest">
                              {selectedDay ? selectedDay.toLocaleDateString('default', { day: 'numeric', month: 'short' }) : 'Upcoming'}
                           </h3>
                           <button onClick={() => { setSelectedDay(new Date()); setIsScheduling(true); }} className="w-8 h-8 bg-blue-50 text-blue-500 rounded-full flex items-center justify-center hover:bg-blue-500 hover:text-white transition-all">
                              <ArrowUpRight size={14} />
                           </button>
                        </div>
                        
                        <div className="space-y-4">
                           {appointments
                              .filter(a => selectedDay ? new Date(a.date).toDateString() === selectedDay.toDateString() : true)
                              .sort((a, b) => a.time.localeCompare(b.time))
                              .map(appt => (
                                 <div key={appt.id} className="p-4 bg-slate-50/50 rounded-2xl border border-slate-100 group">
                                    <div className="flex justify-between items-start mb-2">
                                       <span className="text-[10px] font-black text-blue-500 uppercase tracking-widest">{appt.time}</span>
                                       <button onClick={() => deleteAppointment(appt.id)} className="opacity-0 group-hover:opacity-100 transition-all text-slate-200 hover:text-red-400">
                                          <Trash2 size={12} />
                                       </button>
                                    </div>
                                    <div className="font-bold text-slate-800 text-xs mb-1">{appt.patient}</div>
                                    <div className="text-[10px] text-slate-400 font-medium">{appt.type}</div>
                                 </div>
                              ))}
                           {appointments.length === 0 && (
                              <div className="flex flex-col items-center justify-center py-20 text-slate-300">
                                 <CalendarIcon size={32} strokeWidth={1} className="mb-4 opacity-20" />
                                 <p className="text-[10px] font-bold uppercase tracking-widest">No Appointments</p>
                              </div>
                           )}
                        </div>
                     </div>
                  )}
               </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

// UI Components
function NavItem({ icon, active, onClick }: { icon: any, active: boolean, onClick?: () => void }) {
  return (
    <button onClick={onClick} className={`nav-item ${active ? 'nav-item-active' : 'nav-item-inactive'}`}>
      {icon}
    </button>
  );
}

function StatCard({ title, value, change, desc }: { title: string, value: string, change: string, desc: string }) {
  return (
    <div className="mind-glass p-6">
      <div className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mb-1">{title}</div>
      <div className="flex items-center gap-3 mb-4">
        <span className="text-2xl font-black text-slate-800 tracking-tight">{value}</span>
        <span className={`text-[9px] font-bold px-2 py-0.5 rounded-lg ${change.startsWith('+') ? 'bg-emerald-50 text-emerald-500' : 'bg-blue-50 text-blue-500'}`}>{change}</span>
      </div>
      <div className="text-[10px] text-slate-400 font-medium mb-4">{desc}</div>
      <div className="mind-progress-bg h-2 shadow-inner"><motion.div initial={{ width: 0 }} animate={{ width: '65%' }} className="mind-progress-fill h-full bg-gradient-to-r from-blue-300 to-blue-500" /></div>
    </div>
  );
}

function MetricRow({ label, value, color }: { label: string, value: string, color: string }) {
   return (
      <div className="flex justify-between items-center p-3 bg-slate-50/50 rounded-xl border border-slate-100">
         <span className="text-[10px] font-bold text-slate-400 uppercase">{label}</span>
         <span className={`text-[10px] font-bold text-${color}-600`}>{value}</span>
      </div>
   );
}

function SessionItem({ name, date, active, onClick }: { name: string, date: string, active?: boolean, onClick: () => void }) {
  return (
    <div onClick={onClick} className="flex items-center gap-4 group cursor-pointer">
       <div className={`w-7 h-7 rounded-full flex items-center justify-center ${active ? 'bg-blue-500 text-white shadow-md' : 'bg-slate-50 text-slate-300 group-hover:bg-blue-50 group-hover:text-blue-500'} transition-all`}>
          <Play size={12} className={active ? 'fill-current' : ''} />
       </div>
       <div className="flex-1">
          <div className="text-[11px] font-bold text-slate-700">{name}</div>
          <div className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">{date}</div>
       </div>
    </div>
  );
}

function ReferenceLibrary({ currentDrug }: { currentDrug: string }) {
  const DRUG_DB = [
    {
      name: "Aspirin",
      class: "NSAID / Antiplatelet",
      moa: "Irreversible inhibition of cyclooxygenase (COX-1 and COX-2) via acetylation of a specific serine residue.",
      indications: "Pain, Fever, Myocardial Infarction prevention, Stroke prevention.",
      adrs: ["GI Bleed", "Tinnitus", "Reye Syndrome (pediatric)", "Nausea"],
      contraindications: "Active peptic ulcer, Hemophilia, Children with viral infections.",
      dosage: "81mg (Antiplatelet) to 650mg (Analgesic) q4-6h."
    },
    {
      name: "Lisinopril",
      class: "ACE Inhibitor",
      moa: "Inhibits the Angiotensin Converting Enzyme, preventing conversion of Angiotensin I to II, leading to vasodilation.",
      indications: "Hypertension, Heart Failure, Post-MI management.",
      adrs: ["Dry Cough", "Hyperkalemia", "Angioedema", "Dizziness"],
      contraindications: "History of angioedema, Pregnancy (2nd/3rd trimester), Renal artery stenosis.",
      dosage: "10mg to 40mg once daily."
    },
    {
      name: "Metformin",
      class: "Biguanide",
      moa: "Decreases hepatic glucose production and improves insulin sensitivity by increasing peripheral glucose uptake.",
      indications: "Type 2 Diabetes Mellitus, PCOS (off-label).",
      adrs: ["Lactic Acidosis (rare)", "Diarrhoea", "B12 deficiency", "Nausea"],
      contraindications: "Severe renal impairment (eGFR < 30), Acute metabolic acidosis.",
      dosage: "500mg to 2000mg daily in divided doses."
    }
  ];

  const [selected, setSelected] = useState<any>(DRUG_DB.find(d => d.name.toLowerCase() === currentDrug.toLowerCase()) || DRUG_DB[0]);
  const [searchTerm, setSearchTerm] = useState("");
  const [loading, setLoading] = useState(false);
  const [globalResults, setGlobalResults] = useState<any[]>([]);

  const cleanFDAText = (text: string) => {
    if (!text) return "Information not available.";
    
    let cleaned = text
      .replace(/<[^>]*>/g, '') // Remove HTML
      .replace(/\[[^\]]*\]/g, '') // Remove bracketed references
      .replace(/^[0-9.]+\s+[A-Z ]+(?:DESCRIPTION|INDICATIONS|CONTRAINDICATIONS|ADVERSE|DOSAGE)*/i, '') // Target specific headers
      .replace(/\s+/g, ' ') // Normalize spaces
      .trim();

    // Ensure the first letter isn't cut off by whitespace normalization
    if (cleaned.length > 0) {
      cleaned = cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
    }

    // Break into paragraphs at natural points (sentences)
    // Every 3 sentences, add a double newline to prevent "wall of text"
    const sentences = cleaned.match(/[^.!?]+[.!?]+/g) || [cleaned];
    let result = "";
    sentences.forEach((s, i) => {
      result += s + " ";
      if ((i + 1) % 3 === 0) result += "\n\n";
    });

    return result.trim();
  };

  const searchFDA = async () => {
    if (!searchTerm) return;
    setLoading(true);
    try {
      const res = await fetch(`https://api.fda.gov/drug/label.json?search=openfda.brand_name:"${searchTerm}"+openfda.generic_name:"${searchTerm}"&limit=10`);
      const data = await res.json();
      if (data.results) {
        // Deduplicate by name
        const seen = new Set();
        const mapped = data.results
          .map((r: any) => ({
            name: r.openfda.brand_name?.[0] || r.openfda.generic_name?.[0] || "Unknown Drug",
            class: r.openfda.pharm_class_epc?.[0] || r.openfda.pharm_class_cs?.[0] || "Pharmacological Agent",
            moa: cleanFDAText(r.description?.[0] || r.mechanism_of_action?.[0]),
            indications: cleanFDAText(r.indications_and_usage?.[0]),
            adrs: cleanFDAText(r.adverse_reactions?.[0]),
            contraindications: cleanFDAText(r.contraindications?.[0]),
            dosage: cleanFDAText(r.dosage_and_administration?.[0])
          }))
          .filter((drug: any) => {
            const isDuplicate = seen.has(drug.name.toLowerCase());
            seen.add(drug.name.toLowerCase());
            return !isDuplicate;
          });
        setGlobalResults(mapped);
        if (mapped.length > 0) setSelected(mapped[0]);
      }
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const filteredLocal = DRUG_DB.filter(d => d.name.toLowerCase().includes(searchTerm.toLowerCase()));

  const downloadMonograph = () => {
    const doc = new jsPDF();
    const blue = [59, 130, 246];
    
    // Header
    doc.setFillColor(blue[0], blue[1], blue[2]);
    doc.rect(0, 0, 210, 40, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(24);
    doc.setFont("helvetica", "bold");
    doc.text(selected.name.toUpperCase(), 20, 25);
    doc.setFontSize(10);
    doc.text(`CLINICAL MONOGRAPH | ${selected.class.toUpperCase()}`, 20, 32);
    
    // Body
    doc.setTextColor(30, 41, 59);
    let y = 55;
    
    const addSection = (title: string, content: string, color: number[] = [30, 41, 59]) => {
      // Check for page break
      if (y > 250) {
        doc.addPage();
        y = 20;
      }

      doc.setFontSize(9);
      doc.setTextColor(148, 163, 184);
      doc.text(title.toUpperCase(), 20, y);
      y += 6;
      
      doc.setTextColor(color[0], color[1], color[2]);
      doc.setFontSize(10);
      doc.setFont("helvetica", "normal");
      
      const lines = doc.splitTextToSize(content, 170);
      
      // Handle multi-page content within a section
      lines.forEach((line: string) => {
        if (y > 280) {
          doc.addPage();
          y = 20;
        }
        doc.text(line, 20, y);
        y += 6;
      });
      
      y += 6; // Section spacing
    };

    addSection("Clinical Overview / Mechanism of Action", selected.moa);
    addSection("Indications & Usage", selected.indications);
    addSection("Standard Dosage", selected.dosage);
    addSection("Adverse Reactions", typeof selected.adrs === 'string' ? selected.adrs : selected.adrs.join(', '), [239, 68, 68]);
    addSection("Contraindications", selected.contraindications, [100, 116, 139]);

    // Footer
    doc.setFontSize(8);
    doc.setTextColor(148, 163, 184);
    doc.text(`Generated by Precision Pharmacovigilance Platform on ${new Date().toLocaleDateString()}`, 20, 280);
    
    doc.save(`${selected.name}_Clinical_Monograph.pdf`);
  };

  return (
    <div className="grid grid-cols-12 gap-8 h-full pb-10">
      {/* Sidebar Search */}
      <div className="col-span-3 flex flex-col gap-4">
        <div className="mind-glass p-6 flex flex-col gap-4">
          <div className="relative flex gap-2">
            <input 
              type="text"
              placeholder="Search Global Database..."
              className="flex-1 bg-slate-50 border border-slate-100 rounded-xl px-4 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500/10"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && searchFDA()}
            />
            <button onClick={searchFDA} className="bg-blue-500 text-white p-2 rounded-xl hover:bg-blue-600 transition-all">
               <ArrowUpRight size={14} />
            </button>
          </div>

          <div className="flex flex-col gap-2 max-h-[500px] overflow-y-auto pr-2">
            {searchTerm && globalResults.length > 0 && (
               <div className="mb-4">
                 <div className="text-[10px] font-black text-blue-500 uppercase tracking-widest mb-2 px-2">Global Results</div>
                 {globalResults.map(drug => (
                    <button 
                      key={drug.name + Math.random()}
                      onClick={() => setSelected(drug)}
                      className={`w-full text-left px-4 py-3 rounded-xl transition-all mb-2 ${selected.name === drug.name ? 'bg-blue-500 text-white shadow-lg' : 'hover:bg-blue-50 text-slate-600'}`}
                    >
                      <div className="font-bold text-xs">{drug.name}</div>
                      <div className={`text-[9px] uppercase tracking-widest font-bold mt-0.5 ${selected.name === drug.name ? 'text-blue-100' : 'text-slate-300'}`}>{drug.class}</div>
                    </button>
                 ))}
               </div>
            )}

            <div className="text-[10px] font-black text-slate-300 uppercase tracking-widest mb-2 px-2">Featured Drugs</div>
            {filteredLocal.map(drug => (
              <button 
                key={drug.name}
                onClick={() => setSelected(drug)}
                className={`text-left px-4 py-3 rounded-xl transition-all mb-2 ${selected.name === drug.name ? 'bg-blue-500 text-white shadow-lg' : 'hover:bg-blue-50 text-slate-600'}`}
              >
                <div className="font-bold text-xs">{drug.name}</div>
                <div className={`text-[9px] uppercase tracking-widest font-bold mt-0.5 ${selected.name === drug.name ? 'text-blue-100' : 'text-slate-300'}`}>{drug.class}</div>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Monograph Detail */}
      <div className="col-span-9">
        <div className="mind-glass p-12 h-full overflow-y-auto relative">
          {loading && (
             <div className="absolute inset-0 bg-white/50 backdrop-blur-sm z-50 flex items-center justify-center">
                <div className="flex flex-col items-center gap-4">
                  <div className="w-12 h-12 border-4 border-blue-500 border-t-transparent rounded-full animate-spin" />
                  <span className="text-[10px] font-black uppercase tracking-widest text-blue-500">Querying Global FDA Database...</span>
                </div>
             </div>
          )}
          <div className="flex justify-between items-start mb-12">
            <div>
              <h1 className="text-4xl font-black text-slate-800 tracking-tighter mb-2">{selected.name}</h1>
              <span className="bg-blue-50 text-blue-600 px-4 py-1.5 rounded-full text-[10px] font-black uppercase tracking-widest border border-blue-100">{selected.class}</span>
            </div>
            <div className="flex gap-2">
              <button onClick={downloadMonograph} className="p-3 mind-glass hover:text-blue-500 transition-all"><Download size={18} /></button>
              <button className="p-3 mind-glass hover:text-blue-500 transition-all"><CheckCircle2 size={18} /></button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-12">
            <div className="space-y-10">
              <section>
                <h3 className="text-[10px] font-black text-slate-300 uppercase tracking-[0.2em] mb-4 flex items-center gap-2">
                   <div className="w-1.5 h-1.5 bg-blue-500 rounded-full" /> Clinical Overview / MOA
                </h3>
                <div className="text-sm text-slate-600 leading-relaxed font-medium whitespace-pre-wrap max-h-[400px] overflow-y-auto pr-4 custom-scrollbar">
                  {selected.moa}
                </div>
              </section>

              <section>
                <h3 className="text-[10px] font-black text-slate-300 uppercase tracking-[0.2em] mb-4 flex items-center gap-2">
                   <div className="w-1.5 h-1.5 bg-emerald-500 rounded-full" /> Indications & Usage
                </h3>
                <div className="text-sm text-slate-600 leading-relaxed font-medium whitespace-pre-wrap max-h-[300px] overflow-y-auto pr-4 custom-scrollbar">
                  {selected.indications}
                </div>
              </section>
            </div>

            <div className="space-y-10">
              <section className="bg-red-50/30 p-8 rounded-3xl border border-red-100/50">
                <h3 className="text-[10px] font-black text-red-400 uppercase tracking-[0.2em] mb-6 flex items-center gap-2">
                   <AlertCircle size={14} /> Adverse Reactions
                </h3>
                <div className="text-[11px] text-slate-600 leading-relaxed max-h-[250px] overflow-y-auto pr-4 custom-scrollbar whitespace-pre-wrap">
                   {selected.adrs}
                </div>
              </section>

              <section className="bg-slate-50/50 p-8 rounded-3xl border border-slate-100">
                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em] mb-6 flex items-center gap-2">
                   <ShieldAlert size={14} /> Contraindications
                </h3>
                <div className="text-[11px] text-slate-500 italic leading-relaxed font-medium max-h-[200px] overflow-y-auto pr-4 custom-scrollbar whitespace-pre-wrap">
                  {selected.contraindications}
                </div>
              </section>

              <section>
                <h3 className="text-[10px] font-black text-indigo-400 uppercase tracking-[0.2em] mb-4 flex items-center gap-2">
                   <div className="w-1.5 h-1.5 bg-indigo-500 rounded-full" /> Dosage & Administration
                </h3>
                <div className="text-[11px] text-slate-600 leading-relaxed font-medium whitespace-pre-wrap max-h-[150px] overflow-y-auto pr-4 custom-scrollbar">
                  {selected.dosage}
                </div>
              </section>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function ClinicalOrganMap({ prediction }: { prediction: any }) {
  // Mapping ADR targets to organ groups
  const systems = [
    { id: 'brain', label: 'Neurological', icon: <Brain size={24} />, targets: ["Headache", "Hypoaesthesia", "Pyrexia", "Fatigue"], y: 20 },
    { id: 'lungs', label: 'Respiratory', icon: <Wind size={24} />, targets: ["Dyspnoea", "Wheezing", "Pneumonia", "Lower_respiratory_tract_infection"], y: 50 },
    { id: 'heart', label: 'Cardiovascular', icon: <Activity size={24} />, targets: ["Hypertension", "Pericarditis", "Swelling"], y: 70 },
    { id: 'stomach', label: 'Gastrointestinal', icon: <FlaskConical size={24} />, targets: ["Nausea", "Vomiting", "Diarrhoea", "Abdominal_discomfort", "Helicobacter_infection"], y: 100 },
    { id: 'joints', label: 'Musculoskeletal', icon: <Zap size={24} />, targets: ["Arthralgia", "Rheumatoid_arthritis", "Synovitis", "Hand_deformity", "Joint_swelling"], y: 140 },
    { id: 'skin', label: 'Dermatological', icon: <Shield size={24} />, targets: ["Rash", "Alopecia", "Pemphigus"], y: 170 }
  ];

  const getRiskData = (targets: string[]) => {
    const maxProb = Math.max(...targets.map((t: string) => prediction.adr_probabilities[t] || 0));
    let color = "text-blue-500";
    let bg = "bg-blue-50";
    let label = "Low Risk";
    
    if (maxProb > 0.4) {
      color = "text-red-500";
      bg = "bg-red-50";
      label = "High Risk";
    } else if (maxProb > 0.2) {
      color = "text-amber-500";
      bg = "bg-amber-50";
      label = "Moderate";
    }
    
    return { color, bg, label, prob: maxProb };
  };

  return (
    <div className="w-full flex flex-col gap-4 py-4">
      {systems.map((sys) => {
        const risk = getRiskData(sys.targets);
        return (
          <div key={sys.id} className="flex items-center gap-4 group">
            {/* Icon Circle */}
            <div className={`w-12 h-12 rounded-2xl flex items-center justify-center transition-all duration-500 ${risk.bg} ${risk.color} shadow-sm group-hover:scale-110`}>
              {sys.icon}
            </div>
            
            {/* System Info */}
            <div className="flex-1">
              <div className="flex justify-between items-end mb-1">
                <span className="text-xs font-bold text-slate-700 uppercase tracking-wider">{sys.label}</span>
                <span className={`text-[10px] font-black uppercase tracking-widest ${risk.color}`}>{risk.label}</span>
              </div>
              
              {/* Progress Bar */}
              <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                <motion.div 
                  initial={{ width: 0 }}
                  animate={{ width: `${risk.prob * 100}%` }}
                  transition={{ duration: 1, ease: "easeOut" }}
                  className={`h-full ${risk.prob > 0.4 ? 'bg-red-500' : risk.prob > 0.2 ? 'bg-amber-500' : 'bg-blue-500'}`}
                />
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function HistoryRecord({ name, subtext, date, risk, onRestore, onDelete }: { name: string, subtext: string, date: string, risk: number, onRestore: () => void, onDelete: () => void }) {
  return (
    <div className="mind-glass p-6 flex items-center justify-between hover:border-blue-100 hover:bg-blue-50/10 transition-all group">
       <div className="flex items-center gap-6">
          <div className={`w-2.5 h-2.5 rounded-full ${risk > 0.4 ? 'bg-red-500 shadow-[0_0_10px_rgba(239,68,68,0.3)]' : 'bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.3)]'}`} />
          <div className="text-left">
             <div className="font-bold text-slate-800 text-sm">{name}</div>
             <div className="text-[10px] text-slate-400 font-bold uppercase tracking-widest mt-0.5">{date} • {subtext} • Risk: {(risk * 100).toFixed(1)}%</div>
          </div>
       </div>
       <div className="flex gap-4">
          <button onClick={onRestore} className="p-2 text-blue-400 hover:bg-blue-50 rounded-xl transition-all"><Play size={16} /></button>
          <button onClick={onDelete} className="p-2 text-slate-200 hover:text-red-500 transition-all"><Trash2 size={16} /></button>
       </div>
    </div>
  );
}

function getRadarData(pred: any) {
  if (!pred) return [];
  return Object.entries(pred.adr_probabilities).sort((a: any, b: any) => b[1] - a[1]).slice(0, 8).map(([name, prob]: any) => ({
    subject: name.replace(/_/g, " ").substring(0, 15) + (name.length > 15 ? '..' : ''),
    A: prob * 100,
  }));
}

function getBarData(pred: any) {
  if (!pred) return [];
  return Object.entries(pred.adr_probabilities).sort((a: any, b: any) => b[1] - a[1]).slice(0, 10).map(([name, prob]: any) => ({
    name: name.replace(/_/g, " ").substring(0, 12),
    prob: prob,
  }));
}

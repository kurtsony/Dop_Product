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
  History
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
  const [metadata, setMetadata] = useState<any>(null);
  const [prediction, setPrediction] = useState<any>(null);
  const [activeTab, setActiveTab] = useState("input");
  
  // Form State
  const [patientData, setPatientData] = useState({
    age: 65,
    weight: 80,
    sex: 1, // Male
    bmi: 24.5,
    systolic_bp: 130,
    diastolic_bp: 85,
    fasting_glucose: 95,
    diabetes_diagnosis: 0,
    hypertension_diagnosis: 1,
    prescription_count: 3
  });
  
  const [drugSmiles, setDrugSmiles] = useState("CC(=O)Oc1ccccc1C(=O)O"); // Aspirin
  const [drugName, setDrugName] = useState("Aspirin");
  const [pgxData, setPgxData] = useState({ gene: 1, variant: 2 });
  const [history, setHistory] = useState("");

  useEffect(() => {
    const fetchMetadata = async () => {
      try {
        const res = await axios.get(`${API_BASE}/metadata`);
        setMetadata(res.data);
      } catch (err) {
        console.error("Failed to fetch metadata", err);
      }
    };
    fetchMetadata();
  }, []);

  const handlePredict = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/predict`, {
        patient: patientData,
        drug_smiles: drugSmiles,
        drug_key: drugName,
        pgx_gene_count: pgxData.gene,
        pgx_variant_count: pgxData.variant,
        history_terms: history.split(",").map(t => t.trim()).filter(t => t)
      });
      setPrediction(res.data);
      setActiveTab("results");
    } catch (err) {
      alert("Prediction failed. Make sure the backend is running.");
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const adrRadarData = prediction ? Object.entries(prediction.adr_probabilities)
    .sort((a: any, b: any) => b[1] - a[1])
    .slice(0, 8)
    .map(([name, prob]: any) => ({
      subject: name.replace(/_/g, " "),
      A: prob * 100,
      fullMark: 100,
    })) : [];

  const adrBarData = prediction ? Object.entries(prediction.adr_probabilities)
    .sort((a: any, b: any) => b[1] - a[1])
    .slice(0, 10)
    .map(([name, prob]: any) => ({
      name: name.replace(/_/g, " "),
      prob: prob,
      uncertainty: prediction.adr_uncertainties[name]
    })) : [];

  return (
    <div className="flex h-screen bg-[#05050A] text-white overflow-hidden">
      {/* Sidebar Navigation */}
      <aside className="w-64 border-r border-white/10 bg-white/5 backdrop-blur-xl flex flex-col p-6">
        <div className="flex items-center gap-3 mb-10">
          <div className="p-2 bg-gradient-to-br from-[#5E5CE6] to-[#BF5AF2] rounded-xl">
            <FlaskConical className="w-6 h-6 text-white" />
          </div>
          <h1 className="text-xl font-bold tracking-tight">Pharmaco<span className="text-[#BF5AF2]">AI</span></h1>
        </div>

        <nav className="flex-1 space-y-2">
          <NavItem 
            icon={<LayoutDashboard className="w-5 h-5" />} 
            label="Dashboard" 
            active={activeTab === "input" || activeTab === "results"} 
            onClick={() => setActiveTab(prediction ? "results" : "input")}
          />
          <NavItem 
            icon={<History className="w-5 h-5" />} 
            label="History" 
            active={false}
          />
          <NavItem 
            icon={<Database className="w-5 h-5" />} 
            label="Knowledge Base" 
            active={false}
          />
        </nav>

        <div className="mt-auto p-4 glass-card">
          <div className="flex items-center gap-3 mb-2">
            <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            <span className="text-xs text-white/50 uppercase font-semibold">System Status</span>
          </div>
          <p className="text-sm font-medium">Model v2.4 Online</p>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 overflow-y-auto custom-scrollbar p-10">
        <header className="flex justify-between items-end mb-10">
          <div>
            <h2 className="text-3xl font-bold mb-2">
              {activeTab === "input" ? "Patient Analysis" : "Clinical Risk Profile"}
            </h2>
            <p className="text-white/50">
              {activeTab === "input" ? "Input patient metrics and drug SMILES for ADR screening." : "Multi-modal risk assessment based on late-fusion architecture."}
            </p>
          </div>
          <div className="flex gap-3">
            <button className="glass-button px-4 py-2 flex items-center gap-2 text-sm">
              <Clipboard className="w-4 h-4" /> Import EHR
            </button>
            <button className="bg-gradient-to-r from-[#5E5CE6] to-[#BF5AF2] hover:opacity-90 px-6 py-2 rounded-xl text-sm font-bold shadow-lg shadow-purple-500/20 transition-all">
              Clinical Report
            </button>
          </div>
        </header>

        <AnimatePresence mode="wait">
          {activeTab === "input" ? (
            <motion.div 
              key="input"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="grid grid-cols-12 gap-8"
            >
              {/* Patient Profile Form */}
              <div className="col-span-8 space-y-8">
                <section className="glass-card p-8">
                  <div className="flex items-center gap-3 mb-6">
                    <UserIcon className="w-5 h-5 text-[#5E5CE6]" />
                    <h3 className="text-lg font-bold">Patient Demographics & Labs</h3>
                  </div>
                  <div className="grid grid-cols-3 gap-6">
                    <InputField label="Age (Years)" value={patientData.age} onChange={(v) => setPatientData({...patientData, age: v})} />
                    <InputField label="Weight (kg)" value={patientData.weight} onChange={(v) => setPatientData({...patientData, weight: v})} />
                    <SelectField 
                      label="Biological Sex" 
                      value={patientData.sex} 
                      options={[{l: "Male", v: 1}, {l: "Female", v: 2}]} 
                      onChange={(v) => setPatientData({...patientData, sex: v})} 
                    />
                    <InputField label="BMI" value={patientData.bmi} onChange={(v) => setPatientData({...patientData, bmi: v})} />
                    <InputField label="Systolic BP" value={patientData.systolic_bp} onChange={(v) => setPatientData({...patientData, systolic_bp: v})} />
                    <InputField label="Diastolic BP" value={patientData.diastolic_bp} onChange={(v) => setPatientData({...patientData, diastolic_bp: v})} />
                    <InputField label="Fasting Glucose" value={patientData.fasting_glucose} onChange={(v) => setPatientData({...patientData, fasting_glucose: v})} />
                    <SelectField 
                      label="Hypertension" 
                      value={patientData.hypertension_diagnosis} 
                      options={[{l: "No", v: 0}, {l: "Yes", v: 1}]} 
                      onChange={(v) => setPatientData({...patientData, hypertension_diagnosis: v})} 
                    />
                    <InputField label="Prescriptions" value={patientData.prescription_count} onChange={(v) => setPatientData({...patientData, prescription_count: v})} />
                  </div>
                </section>

                <section className="glass-card p-8">
                  <div className="flex items-center gap-3 mb-6">
                    <FlaskConical className="w-5 h-5 text-[#BF5AF2]" />
                    <h3 className="text-lg font-bold">Drug Structure (SMILES)</h3>
                  </div>
                  <div className="space-y-4">
                    <div className="flex gap-4">
                      <div className="flex-1">
                        <label className="text-xs text-white/40 uppercase font-bold mb-2 block">Drug Name</label>
                        <input 
                          className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 focus:outline-none focus:border-[#BF5AF2] transition-colors"
                          value={drugName}
                          onChange={(e) => setDrugName(e.target.value)}
                        />
                      </div>
                      <div className="flex-[2]">
                        <label className="text-xs text-white/40 uppercase font-bold mb-2 block">SMILES Notation</label>
                        <input 
                          className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 font-mono text-sm focus:outline-none focus:border-[#BF5AF2] transition-colors"
                          value={drugSmiles}
                          onChange={(e) => setDrugSmiles(e.target.value)}
                        />
                      </div>
                    </div>
                    <div className="p-10 border border-dashed border-white/10 rounded-2xl flex items-center justify-center bg-white/[0.02]">
                      <div className="text-center">
                        <Activity className="w-10 h-10 text-white/10 mx-auto mb-3" />
                        <p className="text-sm text-white/30 italic">Molecular Graph Visualization will render here</p>
                      </div>
                    </div>
                  </div>
                </section>
              </div>

              {/* Secondary Inputs */}
              <div className="col-span-4 space-y-8">
                <section className="glass-card p-8">
                  <div className="flex items-center gap-3 mb-6">
                    <Dna className="w-5 h-5 text-accent" />
                    <h3 className="text-lg font-bold">PGx Variants</h3>
                  </div>
                  <div className="space-y-4">
                    <InputField label="Gene Targets" value={pgxData.gene} onChange={(v) => setPgxData({...pgxData, gene: v})} />
                    <InputField label="Variant Count" value={pgxData.variant} onChange={(v) => setPgxData({...pgxData, variant: v})} />
                  </div>
                </section>

                <section className="glass-card p-8">
                  <div className="flex items-center gap-3 mb-6">
                    <History className="w-5 h-5 text-amber-400" />
                    <h3 className="text-lg font-bold">Medical History</h3>
                  </div>
                  <label className="text-xs text-white/40 uppercase font-bold mb-2 block">Recent ADR Terms (Comma separated)</label>
                  <textarea 
                    className="w-full h-32 bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-amber-400 transition-colors custom-scrollbar resize-none"
                    placeholder="e.g. Nausea, Fatigue, Rash..."
                    value={history}
                    onChange={(e) => setHistory(e.target.value)}
                  />
                  <p className="text-[10px] text-white/30 mt-2 italic leading-relaxed">
                    Terms are encoded via Bi-LSTM attention pooling to capture temporal risk patterns.
                  </p>
                </section>

                <button 
                  onClick={handlePredict}
                  disabled={loading}
                  className="w-full py-4 bg-gradient-to-r from-[#5E5CE6] to-[#BF5AF2] rounded-2xl font-bold flex items-center justify-center gap-3 hover:scale-[1.02] active:scale-[0.98] transition-all disabled:opacity-50"
                >
                  {loading ? (
                    <div className="w-6 h-6 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  ) : (
                    <>
                      <TrendingUp className="w-5 h-5" /> Run Risk Analysis
                    </>
                  )}
                </button>
              </div>
            </motion.div>
          ) : (
            <motion.div 
              key="results"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 1.05 }}
              className="space-y-8 pb-20"
            >
              {/* Results Top Row */}
              <div className="grid grid-cols-3 gap-8">
                {/* Seriousness Gauge */}
                <div className="glass-card p-8 col-span-1 relative overflow-hidden">
                  <div className={`absolute inset-0 opacity-10 ${prediction.seriousness_prob > 0.4 ? 'bg-red-500' : 'bg-emerald-500'}`} />
                  <div className="flex justify-between items-start mb-6">
                    <div>
                      <h3 className="text-sm font-semibold text-white/50 uppercase tracking-wider">Seriousness Risk</h3>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="text-4xl font-black">{(prediction.seriousness_prob * 100).toFixed(1)}%</span>
                      </div>
                    </div>
                    {prediction.seriousness_prob > 0.4 ? <ShieldAlert className="w-8 h-8 text-red-500" /> : <CheckCircle2 className="w-8 h-8 text-emerald-500" />}
                  </div>
                  
                  <div className="h-3 bg-white/10 rounded-full mb-6 overflow-hidden">
                    <motion.div 
                      initial={{ width: 0 }}
                      animate={{ width: `${prediction.seriousness_prob * 100}%` }}
                      className={`h-full ${prediction.seriousness_prob > 0.4 ? 'bg-red-500' : 'bg-emerald-500 shadow-[0_0_15px_rgba(16,185,129,0.5)]'}`}
                    />
                  </div>
                  
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-white/40">Uncertainty: ±{(prediction.seriousness_uncertainty * 100).toFixed(1)}%</span>
                    <span className={prediction.seriousness_prob > 0.4 ? "text-red-400" : "text-emerald-400"}>
                      {prediction.seriousness_prob > 0.4 ? "High Severity Potential" : "Low Severity Potential"}
                    </span>
                  </div>
                </div>

                {/* Primary ADRs Radar */}
                <div className="glass-card p-8 col-span-2">
                  <div className="flex items-center justify-between mb-2">
                    <h3 className="text-sm font-semibold text-white/50 uppercase tracking-wider">ADR Signature (Top Targets)</h3>
                    <div className="flex items-center gap-2">
                      <span className="w-3 h-3 rounded-full bg-[#BF5AF2]/50" />
                      <span className="text-xs text-white/40">Predicted Probability</span>
                    </div>
                  </div>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <RadarChart cx="50%" cy="50%" outerRadius="80%" data={adrRadarData}>
                        <PolarGrid stroke="rgba(255,255,255,0.1)" />
                        <PolarAngleAxis dataKey="subject" tick={{ fill: 'rgba(255,255,255,0.5)', fontSize: 10 }} />
                        <PolarRadiusAxis angle={30} domain={[0, 100]} tick={false} axisLine={false} />
                        <Radar
                          name="Risk"
                          dataKey="A"
                          stroke="#BF5AF2"
                          fill="#BF5AF2"
                          fillOpacity={0.3}
                        />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Detailed Probability Chart */}
              <div className="grid grid-cols-12 gap-8">
                <div className="col-span-8 glass-card p-8">
                  <h3 className="text-lg font-bold mb-8 flex items-center gap-3">
                    <TrendingUp className="w-5 h-5 text-[#5E5CE6]" />
                    Probability distribution with MC Dropout bounds
                  </h3>
                  <div className="h-[400px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={adrBarData} layout="vertical" margin={{ left: 100, right: 30 }}>
                        <XAxis type="number" hide domain={[0, 1]} />
                        <YAxis 
                          type="category" 
                          dataKey="name" 
                          stroke="rgba(255,255,255,0.5)" 
                          fontSize={12}
                          width={120}
                        />
                        <Tooltip 
                          cursor={{ fill: 'rgba(255,255,255,0.05)' }}
                          contentStyle={{ backgroundColor: '#1A1A2E', borderColor: 'rgba(255,255,255,0.1)', borderRadius: '12px' }}
                        />
                        <Bar dataKey="prob" radius={[0, 4, 4, 0]} barSize={20}>
                          {adrBarData.map((entry: any, index: number) => (
                            <Cell key={`cell-${index}`} fill={entry.prob > 0.3 ? '#EF4444' : '#3B82F6'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Clinical Report Preview */}
                <div className="col-span-4 glass-card p-8 flex flex-col h-[516px]">
                   <h3 className="text-lg font-bold mb-6 flex items-center gap-3">
                    <Clipboard className="w-5 h-5 text-amber-400" />
                    Clinical Summary
                  </h3>
                  <div className="flex-1 bg-black/40 rounded-2xl p-6 overflow-y-auto custom-scrollbar text-sm font-mono leading-relaxed text-white/70">
                    <pre className="whitespace-pre-wrap">{prediction.report}</pre>
                  </div>
                  <button className="w-full mt-6 py-3 glass-button font-semibold flex items-center justify-center gap-2 hover:bg-white/10">
                    <Download className="w-4 h-4" /> Download PDF Report
                  </button>
                  <button 
                    onClick={() => setActiveTab("input")}
                    className="w-full mt-3 py-3 text-white/40 text-xs hover:text-white transition-colors"
                  >
                    ← Modify Input Parameters
                  </button>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

function NavItem({ icon, label, active, onClick }: { icon: any, label: string, active: boolean, onClick?: () => void }) {
  return (
    <button 
      onClick={onClick}
      className={`w-full flex items-center gap-4 px-4 py-3 rounded-xl transition-all duration-200 ${
        active 
          ? "bg-[#5E5CE6]/10 text-[#5E5CE6] border border-[#5E5CE6]/20 shadow-[0_0_20px_rgba(94,92,230,0.1)]" 
          : "text-white/40 hover:text-white hover:bg-white/5"
      }`}
    >
      {icon}
      <span className="font-semibold text-sm">{label}</span>
      {active && <ChevronRight className="w-4 h-4 ml-auto" />}
    </button>
  );
}

function InputField({ label, value, onChange }: { label: string, value: any, onChange: (v: any) => void }) {
  return (
    <div>
      <label className="text-xs text-white/40 uppercase font-bold mb-2 block tracking-wider">{label}</label>
      <input 
        type="number"
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 focus:outline-none focus:border-[#5E5CE6] transition-colors font-medium"
      />
    </div>
  );
}

function SelectField({ label, value, options, onChange }: { label: string, value: any, options: any[], onChange: (v: any) => void }) {
  return (
    <div>
      <label className="text-xs text-white/40 uppercase font-bold mb-2 block tracking-wider">{label}</label>
      <select 
        value={value}
        onChange={(e) => onChange(parseInt(e.target.value))}
        className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 focus:outline-none focus:border-[#5E5CE6] transition-colors font-medium appearance-none"
      >
        {options.map(opt => <option key={opt.v} value={opt.v} className="bg-[#1A1A2E]">{opt.l}</option>)}
      </select>
    </div>
  );
}

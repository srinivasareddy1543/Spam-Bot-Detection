import React from 'react';
import { motion } from 'framer-motion';
import { FileText, Cpu, Crosshair, Eye } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export default function XAIPage() {
  // Mock global SHAP feature importance data
  const shapData = [
    { feature: 'follower_following_ratio', importance: 0.85, type: 'Behavioral' },
    { feature: 'tweets_per_day', importance: 0.72, type: 'Behavioral' },
    { feature: 'account_age_days', importance: 0.65, type: 'Behavioral' },
    { feature: 'clustering_coefficient', importance: 0.58, type: 'Structural' },
    { feature: 'engagement_ratio', importance: 0.52, type: 'Behavioral' },
    { feature: 'favorites_per_day', importance: 0.45, type: 'Behavioral' },
    { feature: 'bert_embedding_12', importance: 0.38, type: 'Semantic' },
    { feature: 'bert_embedding_45', importance: 0.31, type: 'Semantic' },
    { feature: 'betweenness_centrality', importance: 0.28, type: 'Structural' },
    { feature: 'url_ratio', importance: 0.22, type: 'Behavioral' },
  ].sort((a, b) => a.importance - b.importance); // Recharts horizontal bars need bottom-up sort

  const getColor = (type: string) => {
    if (type === 'Behavioral') return '#3b82f6';
    if (type === 'Semantic') return '#a855f7';
    return '#22c55e';
  };

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      <header>
        <h2 className="text-3xl font-bold text-white tracking-tight">Explainable AI (XAI) Overview</h2>
        <p className="text-slate-400 mt-2">Global interpretability metrics and model forensics derived from SHAP & LIME.</p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="glass-panel p-6 border-blue-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Cpu className="w-5 h-5 text-blue-400" />
            <h3 className="font-semibold text-slate-300">Explainer</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">TreeSHAP</p>
          <p className="text-xs text-slate-400 mt-2">Matrix-mapped tensor resolution</p>
        </div>
        <div className="glass-panel p-6 border-purple-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Crosshair className="w-5 h-5 text-purple-400" />
            <h3 className="font-semibold text-slate-300">LIME Perturbations</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">5,000</p>
          <p className="text-xs text-slate-400 mt-2">Samples per text inference</p>
        </div>
        <div className="glass-panel p-6 border-green-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Eye className="w-5 h-5 text-green-400" />
            <h3 className="font-semibold text-slate-300">Top Modality</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">Behavioral</p>
          <p className="text-xs text-slate-400 mt-2">Drives 71% of global splits</p>
        </div>
        <div className="glass-panel p-6 border-orange-500/20">
          <div className="flex items-center gap-3 mb-2">
            <FileText className="w-5 h-5 text-orange-400" />
            <h3 className="font-semibold text-slate-300">Local Interpretability</h3>
          </div>
          <p className="text-2xl font-bold text-white mt-1">Enabled</p>
          <p className="text-xs text-slate-400 mt-2">Viewable in Investigation Tab</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* SHAP Bar Chart */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-panel p-6 lg:col-span-2 h-[500px]"
        >
          <div className="flex justify-between items-center mb-6">
            <h3 className="text-lg font-semibold text-white">Global Feature Importance (Mean |SHAP|)</h3>
            <div className="flex gap-4 text-xs font-medium">
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-blue-500"></div> Behavioral</div>
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-purple-500"></div> Semantic</div>
              <div className="flex items-center gap-1"><div className="w-2 h-2 rounded-full bg-green-500"></div> Structural</div>
            </div>
          </div>
          
          <ResponsiveContainer width="100%" height="90%">
            <BarChart data={shapData} layout="vertical" margin={{ top: 5, right: 30, left: 60, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={true} vertical={false} />
              <XAxis type="number" stroke="#64748b" />
              <YAxis dataKey="feature" type="category" stroke="#94a3b8" width={140} tick={{ fontSize: 12 }} />
              <Tooltip 
                cursor={{ fill: 'rgba(30, 41, 59, 0.5)' }}
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.95)', borderColor: '#334155', borderRadius: '8px', color: '#f8fafc' }}
                formatter={(value: number) => [`+${value.toFixed(2)}`, 'SHAP Value Contribution']}
              />
              <Bar dataKey="importance" radius={[0, 4, 4, 0]} barSize={24}>
                {shapData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={getColor(entry.type)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </motion.div>

        {/* Narrative Box */}
        <motion.div 
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="glass-panel p-6 lg:col-span-1 h-[500px] flex flex-col"
        >
          <h3 className="text-lg font-semibold text-white mb-4">Forensic Narrative Insights</h3>
          
          <div className="flex-1 space-y-4 overflow-y-auto pr-2 custom-scrollbar">
            <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700/50">
              <h4 className="text-blue-400 font-medium mb-2 text-sm">Behavioral Dominance</h4>
              <p className="text-slate-300 text-sm leading-relaxed">
                The SHAP dependence indicates that the `follower_following_ratio` is the single strongest indicator of bot activity globally. Accounts with ratios below 0.1 (following 10x more than followers) exhibit massive positive SHAP outputs towards the "Bot" class.
              </p>
            </div>
            
            <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700/50">
              <h4 className="text-purple-400 font-medium mb-2 text-sm">Semantic Contributions</h4>
              <p className="text-slate-300 text-sm leading-relaxed">
                While behavioral features drive the baseline, `bert_embedding_12` and `bert_embedding_45` activate strongly when an account bypasses behavioral thresholds (e.g., Social Spambots). LIME analysis confirms these vectors correlate to crypto-scam phrasing and repetitive syntax.
              </p>
            </div>
            
            <div className="p-4 bg-slate-900/50 rounded-lg border border-slate-700/50">
              <h4 className="text-green-400 font-medium mb-2 text-sm">Structural Regularization</h4>
              <p className="text-slate-300 text-sm leading-relaxed">
                `clustering_coefficient` acts as a powerful regularizer. High clustering (closed, tight organic communities) pushes SHAP values heavily negative, actively protecting human accounts from being falsely flagged during viral events.
              </p>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
}

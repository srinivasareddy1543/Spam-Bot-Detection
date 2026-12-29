import React from 'react';
import { motion } from 'framer-motion';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadialBarChart, RadialBar } from 'recharts';
import { Activity, Database, Zap, FileSpreadsheet } from 'lucide-react';

export default function PerformancePage() {
  const modelMetrics = [
    { name: 'CatBoost (Behav.)', F1: 95.6, Precision: 96.1, Recall: 94.8 },
    { name: 'DistilBERT (Sem.)', F1: 88.4, Precision: 89.2, Recall: 87.5 },
    { name: 'GraphSAGE (Struc.)', F1: 82.1, Precision: 84.0, Recall: 80.5 },
    { name: 'Meta-Ensemble', F1: 97.8, Precision: 98.2, Recall: 97.5 },
  ];

  const datasetStats = [
    { name: 'Genuine Users', value: 3474, fill: '#3b82f6' },
    { name: 'Traditional Spambots', value: 1000, fill: '#ef4444' },
    { name: 'Social Spambots', value: 4912, fill: '#f97316' },
    { name: 'Fake Followers', value: 3351, fill: '#a855f7' },
  ];

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      <header>
        <h2 className="text-3xl font-bold text-white tracking-tight">Research & Performance Metrics</h2>
        <p className="text-slate-400 mt-2">Evaluation results across the unified multi-class dataset.</p>
      </header>

      {/* High level metrics */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="glass-panel p-6 border-blue-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Zap className="w-5 h-5 text-blue-400" />
            <h3 className="font-semibold text-slate-300">Ensemble F1 Score</h3>
          </div>
          <p className="text-3xl font-bold text-white">97.8%</p>
          <p className="text-xs text-green-400 mt-2">+2.2% over CatBoost baseline</p>
        </div>
        <div className="glass-panel p-6 border-purple-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Activity className="w-5 h-5 text-purple-400" />
            <h3 className="font-semibold text-slate-300">ROC-AUC</h3>
          </div>
          <p className="text-3xl font-bold text-white">0.991</p>
          <p className="text-xs text-slate-400 mt-2">Macro-averaged across 4 classes</p>
        </div>
        <div className="glass-panel p-6 border-orange-500/20">
          <div className="flex items-center gap-3 mb-2">
            <FileSpreadsheet className="w-5 h-5 text-orange-400" />
            <h3 className="font-semibold text-slate-300">Feature Count</h3>
          </div>
          <p className="text-3xl font-bold text-white">36 + 768</p>
          <p className="text-xs text-slate-400 mt-2">Behavioral + BERT Embeddings</p>
        </div>
        <div className="glass-panel p-6 border-green-500/20">
          <div className="flex items-center gap-3 mb-2">
            <Database className="w-5 h-5 text-green-400" />
            <h3 className="font-semibold text-slate-300">Total Accounts</h3>
          </div>
          <p className="text-3xl font-bold text-white">12,737</p>
          <p className="text-xs text-slate-400 mt-2">Unified from Cresci 2015/2017 & Twibot-20</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Model Comparison Chart */}
        <motion.div 
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          className="glass-panel p-6 h-96"
        >
          <h3 className="text-lg font-semibold text-white mb-6">Model Architecture Comparison</h3>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={modelMetrics} margin={{ top: 20, right: 30, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" vertical={false} />
              <XAxis dataKey="name" stroke="#94a3b8" />
              <YAxis domain={[70, 100]} stroke="#94a3b8" />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', borderColor: '#334155', borderRadius: '8px' }}
                itemStyle={{ color: '#e2e8f0' }}
                cursor={{ fill: 'rgba(51, 65, 85, 0.2)' }}
              />
              <Legend />
              <Bar dataKey="F1" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Precision" fill="#a855f7" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </motion.div>

        {/* Dataset Distribution */}
        <motion.div 
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.2 }}
          className="glass-panel p-6 h-96"
        >
          <h3 className="text-lg font-semibold text-white mb-6">Class Distribution (Unified Dataset)</h3>
          <ResponsiveContainer width="100%" height="100%">
            <RadialBarChart cx="50%" cy="50%" innerRadius="20%" outerRadius="100%" barSize={20} data={datasetStats}>
              <RadialBar
                label={{ position: 'insideStart', fill: '#fff', fontWeight: 600 }}
                background={{ fill: '#1e293b' }}
                dataKey="value"
              />
              <Tooltip 
                contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', borderColor: '#334155', borderRadius: '8px' }}
              />
              <Legend iconSize={10} layout="vertical" verticalAlign="middle" wrapperStyle={{ right: 0 }} />
            </RadialBarChart>
          </ResponsiveContainer>
        </motion.div>
      </div>
      
      <div className="glass-panel p-8 mt-8">
        <h3 className="text-lg font-semibold text-white mb-4">Meta-Learner Soft Voting Weights</h3>
        <p className="text-slate-400 mb-6">Optimized via GridSearchCV over the validation holdout to maximize F1 macro score.</p>
        
        <div className="flex flex-col md:flex-row gap-4 h-12 rounded-lg overflow-hidden font-mono text-sm font-bold text-center">
          <div className="bg-blue-500/80 flex-1 flex items-center justify-center border-r border-slate-900">CatBoost: 0.25</div>
          <div className="bg-purple-500/80 w-1/4 flex items-center justify-center border-r border-slate-900">DistilBERT: 0.05</div>
          <div className="bg-green-500/80 w-2/3 flex items-center justify-center">GraphSAGE: 0.70</div>
        </div>
      </div>
    </div>
  );
}

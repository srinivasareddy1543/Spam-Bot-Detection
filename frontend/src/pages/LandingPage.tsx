import React from 'react';
import { motion } from 'framer-motion';
import { Shield, BrainCircuit, Network, ArrowRight } from 'lucide-react';
import { Link } from 'react-router-dom';

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-slate-950 text-white overflow-hidden selection:bg-blue-500/30 relative">
      {/* Background Orbs */}
      <div className="absolute top-0 inset-x-0 h-screen overflow-hidden pointer-events-none">
        <div className="absolute -top-[20%] -left-[10%] w-[50%] h-[50%] rounded-full bg-blue-600/10 blur-[120px]" />
        <div className="absolute top-[20%] -right-[10%] w-[40%] h-[40%] rounded-full bg-purple-600/10 blur-[120px]" />
      </div>

      <nav className="relative z-10 max-w-7xl mx-auto px-6 py-6 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Shield className="w-8 h-8 text-blue-500 neon-text-blue" />
          <h1 className="text-xl font-bold tracking-tight text-white">SpamBot<span className="text-blue-500">.ai</span></h1>
        </div>
        <Link to="/dashboard" className="px-6 py-2.5 bg-blue-600 hover:bg-blue-500 text-white rounded-lg font-medium transition-colors shadow-[0_0_15px_rgba(37,99,235,0.3)]">
          Launch Console
        </Link>
      </nav>

      <main className="relative z-10 max-w-7xl mx-auto px-6 pt-24 pb-32">
        <div className="text-center max-w-4xl mx-auto space-y-8">
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-full glass-panel border-blue-500/30 text-blue-400 text-sm font-medium mb-4"
          >
            <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
            Hybrid AI Ensemble Architecture v1.0
          </motion.div>
          
          <motion.h1 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="text-6xl md:text-7xl font-bold tracking-tight text-transparent bg-clip-text bg-gradient-to-r from-slate-100 via-white to-slate-400"
          >
            Enterprise-Grade Social <br className="hidden md:block" /> Bot Detection
          </motion.h1>
          
          <motion.p 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="text-xl text-slate-400 max-w-2xl mx-auto leading-relaxed"
          >
            A multi-modal intelligence platform utilizing CatBoost behavioral analysis, DistilBERT semantic parsing, and GraphSAGE topological modeling to achieve unprecedented detection accuracy.
          </motion.p>
          
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 }}
            className="flex items-center justify-center gap-6 pt-8"
          >
            <Link to="/dashboard" className="px-8 py-4 bg-blue-600 hover:bg-blue-500 text-white rounded-xl font-medium transition-colors shadow-[0_0_20px_rgba(37,99,235,0.4)] flex items-center gap-2">
              Enter Platform <ArrowRight className="w-5 h-5" />
            </Link>
          </motion.div>
        </div>

        {/* Architecture Blocks */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 mt-32">
          <motion.div 
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.5 }}
            className="glass-panel p-8"
          >
            <div className="w-12 h-12 bg-blue-500/20 rounded-xl flex items-center justify-center mb-6">
              <Shield className="w-6 h-6 text-blue-400" />
            </div>
            <h3 className="text-xl font-bold text-white mb-3">Behavioral Heuristics</h3>
            <p className="text-slate-400 leading-relaxed">CatBoost-driven analysis parsing 36 distinct profile temporalities and metadata ratios for baseline fraud detection.</p>
          </motion.div>

          <motion.div 
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.6 }}
            className="glass-panel p-8"
          >
            <div className="w-12 h-12 bg-purple-500/20 rounded-xl flex items-center justify-center mb-6">
              <BrainCircuit className="w-6 h-6 text-purple-400" />
            </div>
            <h3 className="text-xl font-bold text-white mb-3">Semantic Parsing</h3>
            <p className="text-slate-400 leading-relaxed">FP16 fine-tuned DistilBERT analyzing contextual timeline data to identify coordinated spam phraseology.</p>
          </motion.div>

          <motion.div 
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.7 }}
            className="glass-panel p-8"
          >
            <div className="w-12 h-12 bg-green-500/20 rounded-xl flex items-center justify-center mb-6">
              <Network className="w-6 h-6 text-green-400" />
            </div>
            <h3 className="text-xl font-bold text-white mb-3">Structural GraphSAGE</h3>
            <p className="text-slate-400 leading-relaxed">PyTorch Geometric community detection isolating suspicious interaction clusters and topological anomalies.</p>
          </motion.div>
        </div>
      </main>
    </div>
  );
}

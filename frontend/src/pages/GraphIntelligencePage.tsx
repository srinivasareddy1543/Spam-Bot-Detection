import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Network, Search, AlertCircle, Share2, Users, ArrowRight } from 'lucide-react';
import { ResponsiveContainer, ScatterChart, Scatter, XAxis, YAxis, ZAxis, Tooltip } from 'recharts';

export default function GraphIntelligencePage() {
  const [activeTab, setActiveTab] = useState<'topology' | 'communities'>('topology');

  // Mock cluster data for presentation purposes
  const clusterData = Array.from({ length: 60 }).map((_, i) => ({
    x: Math.random() * 100,
    y: Math.random() * 100,
    z: Math.random() * 50 + 10, // Size represents degree
    fill: Math.random() > 0.8 ? '#ef4444' : '#3b82f6', // Red = Bot Cluster, Blue = Safe
    id: `Node_${Math.floor(Math.random() * 90000)}`
  }));

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      <header className="flex justify-between items-start">
        <div>
          <h2 className="text-3xl font-bold text-white tracking-tight">Graph Intelligence</h2>
          <p className="text-slate-400 mt-2">GraphSAGE topological analysis and community detection algorithms.</p>
        </div>
        <div className="flex bg-slate-800/50 p-1 rounded-lg border border-slate-700">
          <button 
            onClick={() => setActiveTab('topology')}
            className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${activeTab === 'topology' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-slate-200'}`}
          >
            Topology Map
          </button>
          <button 
            onClick={() => setActiveTab('communities')}
            className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${activeTab === 'communities' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-slate-200'}`}
          >
            Bot Communities
          </button>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Left Sidebar Stats */}
        <div className="lg:col-span-1 space-y-6">
          <div className="glass-panel p-6 border-green-500/20">
            <div className="flex items-center gap-3 mb-2">
              <Network className="w-5 h-5 text-green-400" />
              <h3 className="font-semibold text-slate-300">Graph Edges</h3>
            </div>
            <p className="text-3xl font-bold text-white">4.2M</p>
            <p className="text-xs text-slate-400 mt-2">Follower/Following connections</p>
          </div>
          
          <div className="glass-panel p-6 border-red-500/20">
            <div className="flex items-center gap-3 mb-2">
              <AlertCircle className="w-5 h-5 text-red-400" />
              <h3 className="font-semibold text-slate-300">Isolated Bot Rings</h3>
            </div>
            <p className="text-3xl font-bold text-white">124</p>
            <p className="text-xs text-red-400 mt-2">Highly suspicious clustering detected</p>
          </div>

          <div className="glass-panel p-6">
            <h3 className="font-semibold text-slate-300 mb-4">GNN Engine Status</h3>
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-slate-400">Memory Utilization</span>
                  <span className="text-blue-400">12.4 GB</span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-1.5">
                  <div className="bg-blue-500 h-1.5 rounded-full" style={{ width: '45%' }}></div>
                </div>
              </div>
              <div>
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-slate-400">Embedding Dimension</span>
                  <span className="text-purple-400">64-d</span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-1.5">
                  <div className="bg-purple-500 h-1.5 rounded-full" style={{ width: '100%' }}></div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Main Graph Area */}
        <div className="lg:col-span-3">
          <motion.div 
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            key={activeTab}
            className="glass-panel p-6 h-[600px] flex flex-col"
          >
            <div className="flex justify-between items-center mb-6">
              <h3 className="text-lg font-semibold text-white">
                {activeTab === 'topology' ? 'Global Network Topology Embedding (UMAP)' : 'Detected Bot Communities'}
              </h3>
              <div className="flex gap-4 text-sm">
                <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-blue-500"></div> Genuine Edge</div>
                <div className="flex items-center gap-2"><div className="w-3 h-3 rounded-full bg-red-500 shadow-[0_0_10px_rgba(239,68,68,0.6)]"></div> Malicious Cluster</div>
              </div>
            </div>
            
            <div className="flex-1 bg-slate-950/50 rounded-xl border border-slate-800 overflow-hidden relative">
              {/* Fake grid background for cyber feel */}
              <div className="absolute inset-0 bg-[linear-gradient(rgba(30,41,59,0.3)_1px,transparent_1px),linear-gradient(90deg,rgba(30,41,59,0.3)_1px,transparent_1px)] bg-[size:40px_40px]"></div>
              
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                  <XAxis type="number" dataKey="x" hide />
                  <YAxis type="number" dataKey="y" hide />
                  <ZAxis type="number" dataKey="z" range={[50, 400]} />
                  <Tooltip 
                    cursor={{ strokeDasharray: '3 3' }}
                    contentStyle={{ backgroundColor: 'rgba(15, 23, 42, 0.9)', borderColor: '#334155', borderRadius: '8px', color: '#fff' }}
                    formatter={(value: any, name: string, props: any) => [`Degree: ${Math.round(props.payload.z)}`, props.payload.id]}
                  />
                  <Scatter data={clusterData} fill="#8884d8" animationDuration={1500}>
                    {
                      clusterData.map((entry, index) => (
                        <cell key={`cell-${index}`} fill={entry.fill} style={{ filter: entry.fill === '#ef4444' ? 'drop-shadow(0 0 8px rgba(239, 68, 68, 0.8))' : 'none' }} />
                      ))
                    }
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
              
              {/* Overlay targeting crosshair */}
              <div className="absolute inset-0 pointer-events-none flex items-center justify-center opacity-20">
                <div className="w-[400px] h-[400px] border border-blue-500 rounded-full flex items-center justify-center">
                  <div className="w-[300px] h-[300px] border border-dashed border-blue-400 rounded-full"></div>
                </div>
              </div>
            </div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}

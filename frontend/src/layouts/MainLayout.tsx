import React from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { Shield, LayoutDashboard, Search, Network, BrainCircuit, Activity, BarChart3, Settings, History } from 'lucide-react';
import { clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';

function cx(...inputs: (string | undefined | null | false)[]) {
  return twMerge(clsx(inputs));
}

export default function MainLayout() {
  const navItems = [
    { to: '/dashboard', icon: LayoutDashboard, label: 'Overview' },
    { to: '/investigation', icon: Search, label: 'Investigation' },
    { to: '/graph', icon: Network, label: 'Graph Intelligence' },
    { to: '/xai', icon: BrainCircuit, label: 'Explainable AI' },
    { to: '/analytics', icon: BarChart3, label: 'Analytics' },
    { to: '/performance', icon: Activity, label: 'Performance' },
    { to: '/monitoring', icon: Settings, label: 'Monitoring' },
    { to: '/history', icon: History, label: 'Detection History' },
  ];

  return (
    <div className="flex h-screen overflow-hidden bg-slate-950">
      {/* Sidebar */}
      <aside className="w-64 flex-shrink-0 glass-panel border-y-0 border-l-0 rounded-none z-10">
        <div className="flex items-center gap-3 px-6 py-8 border-b border-slate-700/50">
          <Shield className="w-8 h-8 text-blue-500 neon-text-blue" />
          <h1 className="text-xl font-bold tracking-tight text-white">SpamBot<span className="text-blue-500">.ai</span></h1>
        </div>
        
        <nav className="flex-1 px-4 py-6 space-y-2 overflow-y-auto">
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) => cx(
                "flex items-center gap-3 px-4 py-3 rounded-lg transition-all duration-200 text-sm font-medium",
                isActive 
                  ? "bg-blue-500/10 text-blue-400 border border-blue-500/20 shadow-[0_0_15px_rgba(59,130,246,0.15)]" 
                  : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/50"
              )}
            >
              <item.icon className="w-5 h-5" />
              {item.label}
            </NavLink>
          ))}
        </nav>
        
        <div className="p-4 border-t border-slate-700/50">
          <div className="flex items-center gap-3 px-4 py-3 bg-slate-800/50 rounded-lg border border-slate-700">
            <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse shadow-[0_0_8px_rgba(34,197,94,0.8)]"></div>
            <span className="text-xs text-slate-300 font-medium">System Online</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto relative z-0">
        <Outlet />
      </main>
    </div>
  );
}

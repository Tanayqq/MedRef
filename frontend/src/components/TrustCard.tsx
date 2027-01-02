import { ShieldCheck, FileText } from 'lucide-react';
import type { Citation } from '../services/api';

// Shows only what the answer really cites: no consensus, confidence score or default sources
export function TrustCard({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;

  const passages = [...new Set(citations.map(c => c.source.replace(/_/g, " ").replace(/[\s–]+$/, "")))];

  return (
    <div className="mt-4 p-4 rounded-xl border border-cyan-900/40 bg-gradient-to-br from-[#061121] to-[#0a192f] text-slate-300 text-xs shadow-lg space-y-3">
      <div className="flex items-center gap-2 font-bold text-cyan-400 font-mono-dash tracking-wider uppercase border-b border-cyan-900/30 pb-2.5">
        <ShieldCheck className="h-4 w-4 text-cyan-400" /> Evidence Trust Card: {passages.length} label {passages.length === 1 ? "section" : "sections"} cited
      </div>
      <div className="flex flex-wrap gap-1.5">
        {passages.map(passage => (
          <span key={passage} className="text-[10px] font-mono-dash bg-slate-900/90 text-cyan-300 px-2 py-0.5 rounded border border-cyan-900/50 flex items-center gap-1">
            <FileText className="h-2.5 w-2.5 text-cyan-400" /> {passage}
          </span>
        ))}
      </div>
    </div>
  );
}

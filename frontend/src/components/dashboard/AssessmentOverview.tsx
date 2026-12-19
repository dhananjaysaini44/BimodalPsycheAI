import { Activity, Clock, ShieldCheck } from "lucide-react";

const stats = [
  { label: "Completed", value: "4", sub: "Screenings", icon: Activity },
  { label: "Avg Time", value: "6m 40s", sub: "Duration", icon: Clock },
  { label: "Storage", value: "Encrypted", sub: "Privacy", icon: ShieldCheck },
];

export function AssessmentOverview() {
  return (
    <section className="flex flex-col justify-between rounded-3xl bg-[#2F2F2F] p-6 text-[#F2EDE7] shadow-lg">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-base font-medium text-[#F2EDE7]">Overall Information</h2>
          <p className="mt-1 text-xs text-[#F2EDE7]/65">
            Multimodal sessions & research status
          </p>
        </div>
        <span className="rounded-full bg-[#4F735C] px-2.5 py-1 text-[11px] font-medium text-[#F2EDE7]">
          Active
        </span>
      </div>

      <div className="mt-6 grid grid-cols-3 gap-2.5">
        {stats.map((stat) => {
          const Icon = stat.icon;
          return (
            <div
              key={stat.label}
              className="flex flex-col items-center justify-center rounded-2xl bg-[#F2EDE7] p-3 text-center text-[#2F2F2F]"
            >
              <Icon className="mb-1.5 h-4 w-4 text-[#4F735C]" />
              <span className="text-sm font-bold tracking-tight">
                {stat.value}
              </span>
              <span className="text-[11px] text-[#2F2F2F]/65">{stat.label}</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default AssessmentOverview;

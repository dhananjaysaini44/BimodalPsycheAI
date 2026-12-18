import { CheckCircle2 } from "lucide-react";

const activities = [
  { title: "Multimodal fusion report generated", time: "2 days ago" },
  { title: "Voice calibration check passed", time: "1 week ago" },
  { title: "Research consent preferences updated", time: "2 weeks ago" },
];

export function RecentActivity() {
  return (
    <section className="rounded-3xl border border-[#2F2F2F]/10 bg-white/75 p-6 text-[#2F2F2F] shadow-sm">
      <h2 className="mb-4 text-base font-semibold">Recent Activity</h2>
      <ul className="space-y-3">
        {activities.map((activity) => (
          <li
            key={activity.title}
            className="flex items-center justify-between gap-3 rounded-2xl bg-[#F2EDE7] px-4 py-2.5"
          >
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-[#4F735C]" />
              <span className="text-xs font-medium text-[#2F2F2F]">
                {activity.title}
              </span>
            </div>
            <span className="shrink-0 text-[11px] text-[#2F2F2F]/60">
              {activity.time}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

export default RecentActivity;

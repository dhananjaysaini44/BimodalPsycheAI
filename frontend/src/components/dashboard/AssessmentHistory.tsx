import Link from "next/link";

const historyItems = [
  { id: "PSY-203", date: "Dec 02, 2026", duration: "6m 12s", status: "Completed" },
  { id: "PSY-202", date: "Nov 25, 2026", duration: "7m 05s", status: "Completed" },
  { id: "PSY-201", date: "Nov 18, 2026", duration: "5m 48s", status: "Completed" },
];

export function AssessmentHistory() {
  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold text-[#2F2F2F]">
          Assessment History
        </h2>
        <span className="text-xs text-[#2F2F2F]/60">Last 30 days</span>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        {historyItems.map((item) => (
          <div
            key={item.id}
            className="flex flex-col justify-between rounded-3xl bg-[#2F2F2F] p-5 text-[#F2EDE7] shadow-md"
          >
            <div>
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold">Session {item.id}</span>
                <span className="h-2 w-2 rounded-full bg-[#4F735C]" />
              </div>
              <p className="mt-1 text-xs text-[#F2EDE7]/65">
                {item.date} · {item.duration}
              </p>
            </div>
            <div className="mt-4 flex items-center justify-between">
              <span className="text-xs text-[#F2EDE7]/80">{item.status}</span>
              <Link
                href={`/assessment/${item.id}`}
                className="rounded-full bg-[#4F735C] px-3 py-1 text-xs font-medium text-[#F2EDE7] transition-opacity hover:opacity-90"
              >
                View
              </Link>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export default AssessmentHistory;

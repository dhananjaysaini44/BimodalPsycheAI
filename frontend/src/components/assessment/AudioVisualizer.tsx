const bars = [24, 42, 65, 38, 80, 52, 70, 44, 60, 32, 48, 28];

export function AudioVisualizer() {
  return (
    <div className="flex h-20 items-center justify-center gap-1.5 rounded-xl border border-neutral-200 bg-white px-4">
      {bars.map((height, i) => (
        <span
          key={i}
          className="w-1.5 rounded-full bg-[#4F735C]"
          style={{ height: `${height}%` }}
        />
      ))}
    </div>
  );
}

export default AudioVisualizer;

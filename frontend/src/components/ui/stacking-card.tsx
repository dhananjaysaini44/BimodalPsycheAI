'use client';
import { ReactLenis } from 'lenis/react';
import { useTransform, motion, useScroll, MotionValue } from 'motion/react';
import { useRef, forwardRef } from 'react';
import { ArrowRight, ChevronDown } from 'lucide-react';

export interface ProjectData {
  number?: string;
  title: string;
  description: string;
  linkText?: string;
  href?: string;
  link: string;
  color: string;
}

interface CardProps {
  i: number;
  number: string;
  title: string;
  description: string;
  linkText: string;
  href: string;
  url: string;
  color: string;
  progress: MotionValue<number>;
  range: [number, number];
  targetScale: number;
}

export const Card = ({
  i,
  number,
  title,
  description,
  linkText,
  href,
  url,
  color,
  progress,
  range,
  targetScale,
}: CardProps) => {
  const container = useRef(null);
  const { scrollYProgress } = useScroll({
    target: container,
    offset: ['start end', 'start start'],
  });

  const imageScale = useTransform(scrollYProgress, [0, 1], [1.4, 1]);
  const scale = useTransform(progress, range, [1, targetScale]);

  return (
    <div
      ref={container}
      className='h-screen flex items-center justify-center sticky top-0 px-4'
    >
      <motion.div
        style={{
          background: "#F2EDE7",
          backgroundColor: "#F2EDE7",
          scale,
          top: `calc(-5vh + ${i * 25}px)`,
        }}
        className='flex flex-col relative w-full max-w-5xl min-h-[420px] md:h-[460px] rounded-3xl border border-[rgba(47,47,47,0.12)] !bg-[#F2EDE7] p-6 sm:p-10 origin-top shadow-[0_25px_70px_-15px_rgba(0,0,0,0.45)]'
      >
        <div className='flex items-center justify-between border-b border-[#2F2F2F]/10 pb-4'>
          <span className='text-xs font-semibold uppercase tracking-[0.2em] text-[#4F735C]'>
            {number}
          </span>
          <h2 className='text-xl sm:text-2xl font-serif italic text-[#2F2F2F] tracking-tight text-right'>
            {title}
          </h2>
        </div>

        <div className='flex flex-col md:flex-row h-full mt-6 gap-6 md:gap-10'>
          <div className='w-full md:w-[44%] flex flex-col justify-between'>
            <p className='text-sm sm:text-base leading-relaxed text-[#2F2F2F]'>
              {description}
            </p>
            <div className='pt-4'>
              <a
                href={href}
                className='inline-flex items-center gap-2 text-sm font-semibold text-[#4F735C] hover:text-[#2F2F2F] transition-colors group'
              >
                <span>{linkText}</span>
                <ArrowRight className='w-4 h-4 transition-transform group-hover:translate-x-1' />
              </a>
            </div>
          </div>

          <div className='relative w-full md:w-[56%] h-48 md:h-full rounded-2xl overflow-hidden border border-[#2F2F2F]/10'>
            <motion.div
              className='w-full h-full'
              style={{ scale: imageScale }}
            >
              <img
                src={url}
                alt={title}
                className='absolute inset-0 w-full h-full object-cover'
              />
              <div className='absolute inset-0 bg-gradient-to-t from-[#2F2F2F]/30 via-transparent to-transparent' />
            </motion.div>
          </div>
        </div>
      </motion.div>
    </div>
  );
};

interface ComponentRootProps {
  projects: ProjectData[];
  heading?: string;
}

const Component = forwardRef<HTMLElement, ComponentRootProps>(
  ({ projects, heading = 'Understanding the mind, one voice at a time.' }, _ref) => {
    const container = useRef(null);
    const { scrollYProgress } = useScroll({
      target: container,
      offset: ['start start', 'end end'],
    });

    return (
      <ReactLenis root>
        <section
          id='how-it-works'
          className='bg-[#2F2F2F] text-[#F2EDE7] w-full'
          ref={container}
        >
          <div className='relative h-[55vh] w-full flex flex-col items-center justify-center px-6 text-center'>
            <div className='pointer-events-none absolute inset-0 bg-[linear-gradient(to_right,#4F735C22_1px,transparent_1px),linear-gradient(to_bottom,#4F735C22_1px,transparent_1px)] bg-[size:54px_54px] [mask-image:radial-gradient(ellipse_60%_50%_at_50%_50%,#000_60%,transparent_100%)]' />
            <h2 className='relative z-10 max-w-4xl text-3xl sm:text-5xl lg:text-6xl font-serif italic tracking-tight leading-[1.12] text-[#F2EDE7]'>
              {heading}
            </h2>
          </div>

          <div className='w-full pb-16'>
            {projects.map((project, i) => {
              const targetScale = 1 - (projects.length - i) * 0.05;
              return (
                <Card
                  key={`p_${i}`}
                  i={i}
                  number={project.number ?? `0${i + 1}`}
                  url={project.link}
                  title={project.title}
                  color={project.color}
                  description={project.description}
                  linkText={project.linkText ?? 'See more'}
                  href={project.href ?? '#'}
                  progress={scrollYProgress}
                  range={[i * 0.2, 1]}
                  targetScale={targetScale}
                />
              );
            })}
          </div>
        </section>
      </ReactLenis>
    );
  }
);

Component.displayName = 'Component';

export default Component;

import SlitTypeFaq, { type FaqItem } from "@/components/ui/slit-type-faq";

const psycheFaqItems: FaqItem[] = [
  {
    question: "What is PsycheAI?",
    answer:
      "PsycheAI is an AI-powered voice analysis platform that processes recorded speech to extract acoustic features and generate structured insights using machine learning.",
  },
  {
    question: "How does the voice assessment work?",
    answer:
      "Participants respond to open-ended prompts through voice recordings. The audio is processed through a speech analysis pipeline, where acoustic features are extracted and analyzed using machine learning.",
  },
  {
    question: "What information does PsycheAI collect?",
    answer:
      "PsycheAI processes participant voice recordings along with assessment-related identifiers such as participant ID, session ID, and response ID. The assessment prompt is maintained as metadata.",
  },
  {
    question: "Is my voice recording used to train AI models?",
    answer:
      "PsycheAI uses recorded speech for its defined assessment and analysis pipeline. Whether recordings are used for model training must follow the platform's finalized data usage policy.",
  },
  {
    question: "Does PsycheAI diagnose mental health conditions?",
    answer:
      "No. PsycheAI is designed to analyze speech characteristics and generate structured insights. Its output should not be treated as a medical diagnosis or a substitute for professional evaluation.",
  },
  {
    question: "How is my voice data protected?",
    answer:
      "Audio recordings are handled through a secure processing pipeline with encrypted storage and controlled access mechanisms designed to protect participant data.",
  },
  {
    question: "Who can access my recordings?",
    answer:
      "Access to participant recordings should be restricted to authorized personnel according to the platform's access-control policies.",
  },
  {
    question: "Is my recorded audio stored?",
    answer:
      "Audio recordings are processed and stored as part of the assessment workflow. Specific retention and deletion periods will be governed by the finalized data retention policy.",
  },
  {
    question: "What happens to my audio during analysis?",
    answer:
      "Audio is validated and processed into a standardized format before acoustic feature extraction. The pipeline uses MFCC and eGeMAPS features for structured speech analysis.",
  },
  {
    question: "Can I participate without recording my voice?",
    answer:
      "Voice recording is essential to PsycheAI's voice assessment workflow. Participants need to provide spoken responses for the assessment to be processed.",
  },
];

export function PrivacySection() {
  return (
    <div id="privacy" className="min-h-[100svh] w-full bg-[#F2EDE7]">
      <SlitTypeFaq
        items={psycheFaqItems}
        headline={"Frequently\nAsked Questions"}
        intro="Everything you need to know about PsycheAI, voice assessments, AI-powered speech analysis, and how we handle your data."
        searchLabel="Search questions"
        defaultOpen={[]}
        preset="moss"
        palette={{ paper: "#F2EDE7", ink: "#2F2F2F", onInk: "#F2EDE7" }}
        darkPalette={{ paper: "#2F2F2F", ink: "#4F735C", onInk: "#F2EDE7" }}
        contact={null}
      />
    </div>
  );
}

export default PrivacySection;

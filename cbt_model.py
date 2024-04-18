from nltk.sentiment.vader import SentimentIntensityAnalyzer
from traintest import preprocess_text

class CBTModel:
    def __init__(self, sentiment_model, feeling_model, vectorizer):
        self.sentiment_model = sentiment_model
        self.feeling_model = feeling_model
        self.vectorizer = vectorizer

    def apply_cbt(self, user_input):
        # Detect sentiment using the sentiment model
        sentiment = self.detect_sentiment(user_input)

        # Predict feeling using the feeling model
        feeling = self.predict_feeling(user_input)

        # Apply CBT therapy based on sentiment and feeling
        if sentiment == 'Negative':
            self.apply_negative_cbt(feeling)
        elif sentiment == 'Positive':
            self.apply_positive_cbt(feeling)
        else:
            self.apply_neutral_cbt(feeling)

    def detect_sentiment(self, text):
        sid = SentimentIntensityAnalyzer()
        sentiment_scores = sid.polarity_scores(text)
        if sentiment_scores['compound'] >= 0.05:
            return 'Positive'
        elif sentiment_scores['compound'] <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    def predict_feeling(self, text):
        processed_text = preprocess_text(text)
        text_features = self.vectorizer.transform([processed_text])
        feeling = self.feeling_model.predict(text_features)[0]
        return feeling
    def apply_negative_cbt(self, feeling):
        if feeling == 'Anger':
            print("It seems you're feeling angry. Let's work on managing and coping with this emotion.")
            # Encourage the user to identify the source of their anger
            print("Can you pinpoint what might be causing your anger?")
            anger_source = input()
            # Provide validation and empathy for their feelings
            print(f"I understand. It's normal to feel angry when faced with {anger_source}.")
            # Guide the user to practice deep breathing or relaxation techniques to calm down
            print("Let's try some deep breathing exercises to help calm your anger.")
            print("Take a deep breath in for 4 seconds, hold it for 4 seconds, and then exhale slowly for 4 seconds.")
            # Encourage the user to express their feelings constructively
            print("Once you feel calmer, it might help to express your feelings in a constructive way.")
            print("You could try talking to the person involved or writing down your thoughts.")
            # Change negative thoughts to positive ones
            print("Let's try to change your negative thoughts to positive ones.")
            print(
                "Think about a time when you successfully resolved a conflict or felt proud of how you handled a difficult situation.")
            positive_thought = input()
            print(
                "That's a positive way to approach things! Remembering past successes can help you feel more confident.")

        elif feeling == 'Anxiety':
            print("Feeling anxious can be overwhelming, but we can work through it together.")
            print("Let's start by taking a few deep breaths to help calm your mind and body.")
            user_response = input(
                "Are you feeling any physical symptoms of anxiety, like a racing heart or shallow breathing?")
            if user_response.lower() == 'yes':
                print(
                    "It's important to acknowledge and validate your feelings. Let's take a moment to focus on your breath and try to relax.")
            elif user_response.lower() == 'no':
                print("That's okay. Let's try some relaxation techniques to help ease your anxiety.")
            print(
                "Remember, it's okay to feel anxious, and you're not alone. We can work together to manage these feelings.")

        elif feeling == 'Ashamed':
            print("Feeling ashamed can be difficult, but it's important to remember that everyone makes mistakes.")
            print("Let's explore the source of your shame and work towards self-compassion and forgiveness.")
            user_response = input("What do you think is contributing to your feelings of shame?")
            print(
                "It takes courage to acknowledge and confront feelings of shame. Remember to be gentle with yourself.")
            print("Let's focus on self-acceptance and growth rather than dwelling on past mistakes.")

        elif feeling == 'Boredom':
            print("Feeling bored can be a sign that you're craving stimulation or excitement.")
            print("Let's brainstorm some activities or hobbies that might help alleviate your boredom.")
            user_response = input("Is there something you've been meaning to try or a project you've been wanting to start?")
            print("Exploring new interests or engaging in creative activities can help combat boredom and boost your mood.")
            print("Remember, boredom is a natural feeling, and there are plenty of ways to find joy and fulfillment.")

        elif feeling == 'Bothered':
            print("Feeling bothered by something can be frustrating, but addressing it can lead to resolution.")
            print("Let's identify what's bothering you and explore possible solutions.")
            user_response = input("What's on your mind? What's bothering you?")
            print("Thank you for sharing. It's important to express your concerns and work towards finding peace.")
            print("Let's think about steps you can take to address the issue or find ways to cope with the discomfort.")

        elif feeling == 'Boundary Issues':
            print(
            "Experiencing boundary issues can be challenging, but setting boundaries is an important form of self-care.")
            print("Let's discuss ways you can establish and maintain healthy boundaries in your relationships.")
            user_response = input(
            "Are there specific situations or people where you feel your boundaries are being crossed?")
            print("Identifying your boundaries and communicating them assertively can help protect your well-being.")
            print("Remember, it's okay to prioritize your needs and set limits to maintain healthy relationships.")

        elif feeling == 'Bullied':
           print("Experiencing bullying can be distressing and harmful, but it's important to remember that you are not alone.")
           print("Let's talk about what you're going through and explore strategies to address the situation.")
           user_response = input("Have you experienced bullying before, or is this a new experience?")
           if user_response.lower() == 'yes':
            print("I'm sorry to hear that you've been through this before. Your feelings are valid, and we can work through this together.")
           elif user_response.lower() == 'no':
             print("It's understandable to feel overwhelmed by this experience. Remember, you deserve to feel safe and respected.")
             print("Let's focus on building resilience and finding ways to protect yourself from further harm.")

        elif feeling == 'Burdened':
            print("Feeling burdened can weigh heavily on your mind and spirit, but there are ways to lighten the load.")
            print("Let's start by identifying what's causing you to feel overwhelmed and explore ways to ease your burden.")
            user_response = input("What responsibilities or challenges are you currently facing?")
            print("Thank you for sharing. It's important to acknowledge and address the sources of your burden.")
            print("Let's work together to prioritize tasks, delegate responsibilities, and find support where needed.")

        elif feeling == 'Burnout':
          print("Experiencing burnout can leave you feeling physically, emotionally, and mentally exhausted.")
          print("Let's discuss what's contributing to your burnout and explore strategies for self-care and rejuvenation.")
          user_response = input("Are there specific aspects of your work or personal life that are draining your energy?")
          print("It's important to recognize the signs of burnout and take steps to recharge and replenish your energy.")
          print("Let's focus on self-compassion, setting boundaries, and finding activities that bring you joy and relaxation.")
        elif feeling == 'Career Fulfillment':
            print("Feeling fulfilled in your career is important for overall well-being.")
            print("Let's explore what aspects of your career bring you satisfaction and fulfillment.")
            user_response = input("What do you enjoy most about your current job or career path?")
            print(
                "That's great to hear! Focusing on the aspects of your career that bring you joy can help maintain fulfillment.")
            print(
                "Let's also discuss any areas where you'd like to further develop professionally to enhance your fulfillment.")

        elif feeling == 'Challenged':
            print("Feeling challenged can be an opportunity for growth and development.")
            print("Let's explore the challenges you're facing and how you can overcome them.")
            user_response = input("What specific challenges are you currently dealing with?")
            print("Acknowledging and confronting challenges head-on is the first step toward overcoming them.")
            print("Together, we can develop strategies to tackle these challenges and build resilience.")

        elif feeling == 'Concerned':
            print("Feeling concerned is natural when faced with uncertainty or potential risks.")
            print("Let's address the source of your concern and explore ways to manage it.")
            user_response = input("What is causing you concern?")
            print("Thank you for sharing. It's important to acknowledge your concerns and take steps to address them.")
            print("Let's focus on identifying practical solutions and coping strategies to alleviate your concerns.")

        elif feeling == 'Conflicted':
            print("Feeling conflicted can be challenging when faced with competing desires or priorities.")
            print("Let's explore the reasons behind your conflicting feelings and work towards resolution.")
            user_response = input("What conflicting thoughts or emotions are you experiencing?")
            print(
                "It's normal to feel conflicted at times, but we can work together to clarify your values and priorities.")
            print("Let's consider the pros and cons of different options and explore potential compromises.")

        elif feeling == 'Confused':
                print("Feeling confused can be unsettling, but we can work together to clarify things.")
                print("Let's start by identifying what's causing your confusion.")
                user_response = input("What specific situation or issue are you feeling confused about?")
                print("Thank you for sharing. It's important to acknowledge your confusion and seek clarity.")
                print("Let's break down the problem into smaller components and explore possible solutions.")

        elif feeling == 'Cultural Disconnection':
                print(
                    "Experiencing cultural disconnection can be distressing, but it's important to honor your cultural identity.")
                print("Let's discuss your experiences and explore ways to reconnect with your cultural roots.")
                user_response = input("What aspects of your cultural heritage do you feel disconnected from?")
                print("Your cultural identity is an integral part of who you are, and it's valid to seek connection.")
                print(
                    "Let's explore opportunities to engage with your culture, whether through traditions, community, or self-expression.")

        elif feeling == 'Defeated':
                print(
                    "Feeling defeated can be demoralizing, but it's important to remember that setbacks are part of the journey.")
                print("Let's explore what led to this feeling of defeat and discuss strategies for moving forward.")
                user_response = input("What specific challenges or setbacks have contributed to your sense of defeat?")
                print(
                    "It's understandable to feel discouraged, but it's also an opportunity for resilience and growth.")
                print("Let's focus on identifying lessons learned and developing a plan to overcome obstacles.")

        elif feeling == 'Demoralized':
                print(
                    "Feeling demoralized can be emotionally draining, but it's possible to regain a sense of hope and purpose.")
                print(
                    "Let's explore the factors contributing to your demoralization and work towards restoring your morale.")
                user_response = input("What events or circumstances have led to your feelings of demoralization?")
                print("Thank you for sharing. It's important to acknowledge and validate your emotions.")
                print("Let's focus on rebuilding your confidence and finding sources of inspiration and support.")
        elif feeling == 'Dependency':
                print("Feeling dependent on others can impact your sense of autonomy and self-worth.")
                print(
                    "Let's explore the underlying reasons for your feelings of dependency and work towards fostering independence.")
                user_response = input("What situations or relationships make you feel dependent?")
                print("Understanding your dependency patterns is the first step towards reclaiming your independence.")
                print("Let's focus on building self-reliance and setting healthy boundaries.")

        elif feeling == 'Depressed':
                print("Experiencing depression can be overwhelming, but it's possible to find support and healing.")
                print("Let's talk about what you're going through and explore ways to manage your depression.")
                user_response = input(
                    "Are you currently receiving any professional support or treatment for your depression?")
                if user_response.lower() == 'yes':
                    print("That's great to hear. It's important to continue working with your healthcare provider.")
                elif user_response.lower() == 'no':
                    print("It may be helpful to consider seeking professional support to address your depression.")
                    print(
                        "Remember, you don't have to go through this alone. There are resources and people who can help.")
                print("Let's focus on self-care, coping strategies, and accessing support networks.")

        elif feeling == 'Devastated':
                print(
                    "Feeling devastated can be emotionally overwhelming, but it's possible to find strength and resilience.")
                print("Let's talk about what's causing your feelings of devastation and explore ways to cope.")
                user_response = input("What events or circumstances have led to your sense of devastation?")
                print("Thank you for sharing. It's important to acknowledge the impact of these experiences.")
                print("Let's focus on rebuilding your sense of hope and finding sources of support and encouragement.")
        elif feeling == 'Dependency':
            print("Feeling dependent on others can impact your sense of autonomy and self-worth.")
            print(
                "Let's explore the underlying reasons for your feelings of dependency and work towards fostering independence.")
            user_response = input("What situations or relationships make you feel dependent?")
            print("Understanding your dependency patterns is the first step towards reclaiming your independence.")
            print("Let's focus on building self-reliance and setting healthy boundaries.")

        elif feeling == 'Depressed':
            print("Experiencing depression can be overwhelming, but it's possible to find support and healing.")
            print("Let's talk about what you're going through and explore ways to manage your depression.")
            user_response = input(
                "Are you currently receiving any professional support or treatment for your depression?")
            if user_response.lower() == 'yes':
                print("That's great to hear. It's important to continue working with your healthcare provider.")
            elif user_response.lower() == 'no':
                print("It may be helpful to consider seeking professional support to address your depression.")
                print("Remember, you don't have to go through this alone. There are resources and people who can help.")
            print("Let's focus on self-care, coping strategies, and accessing support networks.")

        elif feeling == 'Devastated':
            print(
                "Feeling devastated can be emotionally overwhelming, but it's possible to find strength and resilience.")
            print("Let's talk about what's causing your feelings of devastation and explore ways to cope.")
            user_response = input("What events or circumstances have led to your sense of devastation?")
            print("Thank you for sharing. It's important to acknowledge the impact of these experiences.")
            print("Let's focus on rebuilding your sense of hope and finding sources of support and encouragement.")

        elif feeling == 'Disappointment':
            print("Experiencing disappointment is a natural part of life, but it can still be difficult to cope with.")
            print("Let's explore the source of your disappointment and identify ways to manage these feelings.")
            user_response = input("What were your expectations in this situation?")
            print("It's normal to feel let down when our expectations aren't met.")
            print("Let's focus on reframing your perspective and finding silver linings in this situation.")

        elif feeling == 'Disconnection':
            print("Feeling disconnected from others or from yourself can be distressing.")
            print("Let's explore what's causing this sense of disconnection and work towards reconnecting.")
            user_response = input("Do you feel disconnected from others, yourself, or both?")
            print("Acknowledging your feelings of disconnection is an important first step.")
            print("Let's focus on rebuilding connections and fostering a sense of belonging.")

        elif feeling == 'Discouragement':
            print(
                "Experiencing discouragement can make it challenging to stay motivated, but it's possible to overcome.")
            print(
                "Let's talk about what's causing your feelings of discouragement and explore ways to regain momentum.")
            user_response = input("What goals or aspirations are you feeling discouraged about?")
            print("Remember, setbacks are a natural part of any journey.")
            print("Let's focus on setting realistic expectations and celebrating small victories.")

        elif feeling == 'Disgusted':
            print("Feeling disgusted can be a strong emotional reaction, but it's important to understand its root.")
            print("Let's explore what's triggering your feelings of disgust and how we can address them.")
            user_response = input("What specifically is causing you to feel disgusted?")
            print("Your feelings are valid, and it's okay to be repulsed by certain things.")
            print(
                "Let's focus on finding ways to cope with these feelings and minimize their impact on your well-being.")

        elif feeling == 'Disheartened':
            print("Feeling disheartened can be dispiriting, but there are ways to reignite your optimism.")
            print(
                "Let's discuss what's contributing to your feelings of disheartenment and explore avenues for renewal.")
            user_response = input("What recent events or circumstances have left you feeling disheartened?")
            print("It's understandable to feel discouraged when faced with setbacks.")
            print("Let's focus on finding sources of inspiration and resilience to help you bounce back.")

        elif feeling == 'Dismissed':
            print("Feeling dismissed or invalidated can be hurtful, but your feelings matter and deserve to be heard.")
            print("Let's talk about what led to your sense of being dismissed and how we can address it.")
            user_response = input("In what situations do you feel dismissed or overlooked?")
            print("Your experiences are valid, and it's important to express your feelings.")
            print(
                "Let's focus on assertiveness and effective communication to ensure your needs are recognized and respected.")
        elif feeling == 'Disoriented':
            print("Feeling disoriented can be unsettling, but there are ways to regain your sense of direction.")
            print(
                "Let's explore what's causing your feelings of disorientation and work towards clarity and stability.")
            user_response = input("Do you feel disoriented due to a specific event or circumstance?")
            print(
                "Acknowledging your feelings of disorientation is the first step towards finding your bearings again.")
            print("Let's focus on grounding techniques and creating a sense of order in your surroundings.")

        elif feeling == 'Dissatisfied':
            print("Experiencing dissatisfaction can signal a need for change or reassessment.")
            print(
                "Let's discuss what aspects of your life are leaving you feeling dissatisfied and explore potential solutions.")
            user_response = input("What areas of your life are you feeling dissatisfied with?")
            print("Your feelings of dissatisfaction may be indicating areas where you'd like to see improvement.")
            print("Let's focus on setting goals and taking steps towards creating a more fulfilling life.")

        elif feeling == 'Distraction':
            print("Feeling distracted can make it challenging to focus and be present in the moment.")
            print("Let's explore what's causing your distractions and work towards regaining your focus.")
            user_response = input("What are the main distractions you're experiencing?")
            print(
                "Identifying your distractions is the first step towards minimizing their impact on your productivity.")
            print("Let's focus on creating a conducive environment and implementing strategies to stay focused.")

        elif feeling == 'Distress':
            print("Experiencing distress can be overwhelming, but it's important to address its underlying causes.")
            print("Let's talk about what's contributing to your distress and explore coping mechanisms.")
            user_response = input("What events or circumstances are triggering your feelings of distress?")
            print("Your feelings of distress are valid, and it's important to take steps to manage them.")
            print("Let's focus on self-care, stress management techniques, and seeking support when needed.")

        elif feeling == 'Drained':
            print("Feeling drained can leave you feeling depleted and lacking in energy.")
            print("Let's explore what's draining your energy and work towards replenishing it.")
            user_response = input("What factors do you think are contributing to your feelings of being drained?")
            print("Acknowledging your feelings of depletion is the first step towards recharging.")
            print("Let's focus on self-care activities and setting boundaries to protect your energy.")

        elif feeling == 'Drowning':
            print(
                "Feeling like you're drowning in responsibilities or emotions can be overwhelming, but you're not alone.")
            print(
                "Let's discuss what's contributing to your sense of being overwhelmed and explore ways to stay afloat.")
            user_response = input("What responsibilities or emotions are weighing heavily on you?")
            print("Your feelings are valid, and it's important to take steps to address them.")
            print(
                "Let's focus on prioritizing tasks, seeking support, and practicing self-compassion during challenging times.")
        elif feeling == 'Embarrassed':
            print(
                "Feeling embarrassed can be uncomfortable, but it's important to remember that everyone experiences it.")
            print("Let's explore what's causing your feelings of embarrassment and work towards self-acceptance.")
            user_response = input("What situation or event triggered your feelings of embarrassment?")
            print("Acknowledging your feelings of embarrassment is the first step towards overcoming them.")
            print("Let's focus on self-compassion and reframing the situation in a more positive light.")

        elif feeling == 'Emotional Loss':
            print("Experiencing emotional loss can be deeply painful and challenging to navigate.")
            print("Let's talk about your feelings of loss and explore ways to honor and process your emotions.")
            user_response = input("What or who have you lost that's causing you emotional pain?")
            print("Your feelings of loss are valid, and it's important to allow yourself to grieve.")
            print(
                "Let's focus on self-care, seeking support from others, and finding healthy ways to cope with your emotions.")

        elif feeling == 'Emptiness':
            print("Feeling a sense of emptiness can leave you feeling disconnected and numb.")
            print(
                "Let's explore what's contributing to your feelings of emptiness and work towards finding fulfillment.")
            user_response = input("What do you think is causing your sense of emptiness?")
            print("Acknowledging your feelings of emptiness is the first step towards finding meaning and purpose.")
            print("Let's focus on activities and relationships that bring you joy and a sense of fulfillment.")

        elif feeling == 'Enraged':
            print(
                "Feeling enraged can be intense and overwhelming, but it's important to find healthy ways to manage it.")
            print("Let's talk about what's triggering your feelings of rage and explore coping strategies.")
            user_response = input("What situation or event sparked your feelings of rage?")
            print("Your feelings of rage are valid, but it's important to express them in constructive ways.")
            print("Let's focus on calming techniques, assertive communication, and finding outlets for your anger.")

        elif feeling == 'Envious':
            print("Experiencing envy can be uncomfortable, but it's a natural human emotion.")
            print("Let's explore what's triggering your feelings of envy and work towards cultivating gratitude.")
            user_response = input("What or who are you feeling envious of?")
            print("Acknowledging your feelings of envy is the first step towards overcoming them.")
            print("Let's focus on celebrating the successes of others and finding contentment in your own journey.")

        elif feeling == 'Excluded':
            print("Feeling excluded can be isolating and hurtful, but it's important to remember your worth.")
            print("Let's talk about what's making you feel excluded and explore ways to foster connection.")
            user_response = input("In what situations do you feel excluded?")
            print("Your feelings of exclusion are valid, and it's important to seek inclusion and belonging.")
            print("Let's focus on building supportive relationships and engaging in activities where you feel valued.")

        elif feeling == 'Exhausted':
            print(
                "Feeling exhausted can impact every aspect of your life, but there are ways to replenish your energy.")
            print("Let's explore what's draining your energy and work towards rejuvenation.")
            user_response = input("What factors do you think are contributing to your feelings of exhaustion?")
            print("Acknowledging your feelings of exhaustion is the first step towards prioritizing self-care.")
            print("Let's focus on restorative activities, setting boundaries, and finding balance in your life.")

        elif feeling == 'Existential Dread':
            print("Experiencing existential dread can be unsettling, but it's a common part of the human experience.")
            print(
                "Let's talk about what's triggering your feelings of existential dread and explore ways to find meaning.")
            user_response = input("What aspects of life are causing you existential dread?")
            print("Acknowledging your feelings of dread is the first step towards finding existential fulfillment.")
            print("Let's focus on existential exploration, self-reflection, and embracing uncertainty.")

        elif feeling == 'External Approval':
            print("Seeking external approval can be exhausting and unsustainable in the long run.")
            print("Let's explore your relationship with external validation and work towards self-acceptance.")
            user_response = input("In what areas of your life do you feel pressure to seek external approval?")
            print(
                "Your worth isn't defined by external validation. Let's focus on cultivating self-worth and authenticity.")
            print(
                "Let's explore activities and relationships that align with your values and bring you genuine fulfillment.")
        elif feeling == 'Fatigue':
            print("Feeling fatigued can be draining, but it's important to prioritize self-care and rest.")
            print("Let's explore what's contributing to your fatigue and work towards replenishing your energy.")
            user_response = input("What factors do you think are causing your feelings of fatigue?")
            print("Acknowledging your feelings of fatigue is the first step towards prioritizing your well-being.")
            print("Let's focus on restorative activities, setting boundaries, and finding balance in your life.")

        elif feeling == 'Fear':
            print("Feeling fear is a natural response to perceived threats, but it's important to address it.")
            print("Let's talk about what's triggering your feelings of fear and explore coping strategies.")
            user_response = input("What specific situations or outcomes are you afraid of?")
            print("Acknowledging your feelings of fear is the first step towards overcoming them.")
            print(
                "Let's focus on building resilience, challenging irrational thoughts, and practicing self-compassion.")

        elif feeling == 'Fear of Change':
            print("Fear of change is common, but it's also an opportunity for growth and transformation.")
            print("Let's explore what changes are causing you anxiety and work towards embracing uncertainty.")
            user_response = input("What changes in your life are you afraid of?")
            print("Change can be uncomfortable, but it also brings new possibilities and opportunities.")
            print("Let's focus on reframing change as a positive force for growth and adaptation.")

        elif feeling == 'Fear of Conflict':
            print("Feeling afraid of conflict is understandable, but it's important to address underlying issues.")
            print(
                "Let's talk about what conflicts are triggering your fear and explore constructive ways to address them.")
            user_response = input("What specific conflicts or disagreements are you afraid of?")
            print(
                "Avoiding conflict can lead to resentment and misunderstanding. Let's focus on assertive communication.")
            print(
                "Remember, addressing conflicts openly and honestly can lead to greater understanding and resolution.")

        elif feeling == 'Fear of Consequences':
            print("Fear of consequences can be paralyzing, but it's important to confront your fears.")
            print("Let's talk about what consequences are worrying you and explore proactive solutions.")
            user_response = input("What potential outcomes are you afraid of?")
            print("Acknowledging your fears is the first step towards taking control of your actions and decisions.")
            print(
                "Let's focus on problem-solving, risk assessment, and developing resilience to face potential challenges.")

        elif feeling == 'Fear of Failure':
            print("Feeling afraid of failure is common, but it's important to reframe it as a learning opportunity.")
            print("Let's explore what specific tasks or goals are triggering your fear and work towards overcoming it.")
            user_response = input("What outcomes are you afraid of failing at?")
            print(
                "Failure is not a reflection of your worth. Let's focus on embracing challenges and learning from setbacks.")
            print("Remember, every failure brings you one step closer to success.")

        elif feeling == 'Fear of Judgment':
            print("Feeling afraid of judgment is natural, but it's important to prioritize self-acceptance.")
            print(
                "Let's talk about what specific situations or people are triggering your fear and work towards overcoming it.")
            user_response = input("Who or what situations are you afraid of being judged by?")
            print(
                "Acknowledging your fear of judgment is the first step towards building self-confidence and resilience.")
            print("Let's focus on self-compassion, authenticity, and surrounding yourself with supportive individuals.")

        elif feeling == 'Fear of Mistakes':
            print("Feeling afraid of making mistakes is common, but it's important to embrace imperfection.")
            print(
                "Let's explore what specific tasks or decisions are triggering your fear and work towards overcoming it.")
            user_response = input("What mistakes are you afraid of making?")
            print("Mistakes are opportunities for growth and learning. Let's focus on resilience and self-compassion.")
            print("Remember, no one is perfect, and it's okay to make mistakes along the way.")
        elif feeling == 'Fear of Personal Failure':
            print(
                "Feeling afraid of personal failure can be daunting, but it's important to recognize your capabilities.")
            print(
                "Let's explore what specific goals or endeavors are triggering your fear and work towards overcoming it.")
            user_response = input("What personal goals or aspirations are you afraid of failing at?")
            print("Acknowledging your fear of personal failure is the first step towards building self-confidence.")
            print("Let's focus on setting realistic goals, celebrating progress, and embracing a growth mindset.")

        elif feeling == 'Fear of Public Speaking':
            print(
                "Feeling afraid of public speaking is common, but it's also an opportunity for growth and development.")
            print(
                "Let's talk about what specific aspects of public speaking are triggering your fear and work towards overcoming it.")
            user_response = input("What situations or events involving public speaking are you afraid of?")
            print("Public speaking is a skill that can be developed with practice and preparation.")
            print(
                "Let's focus on building confidence, refining communication skills, and managing performance anxiety.")

        elif feeling == 'Fear of Rejection':
            print("Feeling afraid of rejection is natural, but it's important to recognize your worth and resilience.")
            print(
                "Let's explore what specific situations or relationships are triggering your fear and work towards overcoming it.")
            user_response = input("What potential rejections are you afraid of experiencing?")
            print(
                "Rejection is not a reflection of your value as a person. Let's focus on self-acceptance and resilience.")
            print("Remember, rejection can lead to new opportunities and personal growth.")

        elif feeling == 'Fear of Social Judgment':
            print(
                "Feeling afraid of social judgment can be isolating, but it's important to prioritize self-compassion.")
            print(
                "Let's talk about what specific social situations or interactions are triggering your fear and work towards overcoming it.")
            user_response = input("What social situations or groups are you afraid of being judged by?")
            print("Acknowledging your fear of social judgment is the first step towards building self-confidence.")
            print("Let's focus on authenticity, assertiveness, and surrounding yourself with supportive individuals.")
        elif feeling == 'Fear of the Unknown':
            print("Feeling fearful of the unknown is a common experience, especially when facing uncertainty.")
            print("Let's explore what specific aspects of the unknown are triggering your fear.")
            user_response = input("What uncertainties are causing you to feel afraid? ")
            print("Acknowledging your fears is the first step towards finding ways to cope with uncertainty.")
            print(
                "Let's focus on building resilience, practicing self-compassion, and embracing uncertainty as part of life's journey.")

        elif feeling == 'Frustration':
            print("Feeling frustrated can be challenging, especially when faced with obstacles or setbacks.")
            print(
                "Let's talk about what's causing you to feel frustrated and explore ways to overcome these challenges.")
            user_response = input("What specific situations or difficulties are frustrating you? ")
            print("Acknowledging your frustrations is the first step towards finding solutions.")
            print("Let's focus on problem-solving, seeking support, and practicing patience during challenging times.")

        elif feeling == 'Grieving':
            print(
                "Experiencing grief is a natural response to loss, whether it's the loss of a loved one or something else.")
            print("Let's talk about your feelings of grief and work on finding ways to honor your emotions.")
            user_response = input("What loss are you grieving? ")
            print("It's important to allow yourself to grieve and process your emotions in your own time.")
            print(
                "Let's focus on self-care, seeking support from others, and finding ways to remember and cherish what you've lost.")

        elif feeling == 'Guilty':
            print(
                "Feeling guilty can weigh heavily on your mind and spirit, but it's important to remember that everyone makes mistakes.")
            print("Let's explore what's causing you to feel guilty and work on finding ways to forgive yourself.")
            user_response = input("What actions or decisions are you feeling guilty about? ")
            print("Acknowledging and taking responsibility for your actions is the first step towards healing.")
            print("Let's focus on self-forgiveness, learning from your mistakes, and making amends where possible.")

        elif feeling == 'Haunted':
            print(
                "Feeling haunted by past experiences or memories can be distressing, but it's possible to find peace.")
            print("Let's talk about the thoughts or memories that are haunting you and work on processing them.")
            user_response = input("What past experiences are causing you distress? ")
            print("It's important to acknowledge and validate your feelings, even if they're painful.")
            print(
                "Let's focus on coping strategies, such as therapy, mindfulness, and self-care, to help you find healing.")

        elif feeling == 'Heartbroken':
            print("Experiencing heartbreak can be incredibly painful, but it's possible to heal and find hope.")
            print("Let's talk about your feelings of heartbreak and work on processing your emotions.")
            user_response = input("What has caused your heartbreak? ")
            print("Allowing yourself to feel and express your emotions is an important part of the healing process.")
            print(
                "Let's focus on self-compassion, seeking support from loved ones, and finding healthy ways to cope with your grief.")

        elif feeling == 'Hopeless':
            print("Feeling hopeless can be overwhelming, but it's important to remember that there is always hope.")
            print(
                "Let's talk about what's causing you to feel hopeless and work on finding sources of hope and resilience.")
            user_response = input("What situations or thoughts are contributing to your feelings of hopelessness? ")
            print("It's normal to experience moments of hopelessness, but it's temporary.")
            print(
                "Let's focus on finding hope, setting achievable goals, and taking small steps towards positive change.")

        elif feeling == 'Hunger':
            print("Experiencing hunger can be a physical or emotional sensation, and it's important to address both.")
            print("Let's talk about what type of hunger you're experiencing and work on finding nourishment.")
            user_response = input("Are you experiencing physical hunger, emotional hunger, or both? ")
            if 'physical' in user_response.lower():
                print("It's important to listen to your body's signals and nourish yourself with healthy food.")
                print(
                    "Let's focus on making nutritious food choices and eating mindfully to satisfy your physical hunger.")
            elif 'emotional' in user_response.lower():
                print("Emotional hunger can stem from a variety of sources, such as stress, boredom, or loneliness.")
                print(
                    "Let's explore what emotions are triggering your hunger and find alternative ways to address them.")
                print(
                    "Let's focus on practicing self-care, engaging in enjoyable activities, and seeking support when needed.")
        elif feeling == 'Disoriented':
            print("Feeling disoriented can be unsettling, but there are ways to regain your sense of direction.")
            print(
                "Let's explore what's causing your feelings of disorientation and work towards clarity and stability.")
            user_response = input("Do you feel disoriented due to a specific event or circumstance?")
            print(
                "Acknowledging your feelings of disorientation is the first step towards finding your bearings again.")
            print("Let's focus on grounding techniques and creating a sense of order in your surroundings.")

        elif feeling == 'Dissatisfied':
            print("Experiencing dissatisfaction can signal a need for change or reassessment.")
            print(
                "Let's discuss what aspects of your life are leaving you feeling dissatisfied and explore potential solutions.")
            user_response = input("What areas of your life are you feeling dissatisfied with?")
            print("Your feelings of dissatisfaction may be indicating areas where you'd like to see improvement.")
            print("Let's focus on setting goals and taking steps towards creating a more fulfilling life.")

        elif feeling == 'Distraction':
            print("Feeling distracted can make it challenging to focus and be present in the moment.")
            print("Let's explore what's causing your distractions and work towards regaining your focus.")
            user_response = input("What are the main distractions you're experiencing?")
            print(
                "Identifying your distractions is the first step towards minimizing their impact on your productivity.")
            print("Let's focus on creating a conducive environment and implementing strategies to stay focused.")

        elif feeling == 'Distress':
            print("Experiencing distress can be overwhelming, but it's important to address its underlying causes.")
            print("Let's talk about what's contributing to your distress and explore coping mechanisms.")
            user_response = input("What events or circumstances are triggering your feelings of distress?")
            print("Your feelings of distress are valid, and it's important to take steps to manage them.")
            print("Let's focus on self-care, stress management techniques, and seeking support when needed.")

        elif feeling == 'Drained':
            print("Feeling drained can leave you feeling depleted and lacking in energy.")
            print("Let's explore what's draining your energy and work towards replenishing it.")
            user_response = input("What factors do you think are contributing to your feelings of being drained?")
            print("Acknowledging your feelings of depletion is the first step towards recharging.")
            print("Let's focus on self-care activities and setting boundaries to protect your energy.")

        elif feeling == 'Drowning':
            print(
                "Feeling like you're drowning in responsibilities or emotions can be overwhelming, but you're not alone.")
            print(
                "Let's discuss what's contributing to your sense of being overwhelmed and explore ways to stay afloat.")
            user_response = input("What responsibilities or emotions are weighing heavily on you?")
            print("Your feelings are valid, and it's important to take steps to address them.")
            print(
                "Let's focus on prioritizing tasks, seeking support, and practicing self-compassion during challenging times.")
        elif feeling == 'Embarrassed':
            print(
                "Feeling embarrassed can be uncomfortable, but it's important to remember that everyone experiences it.")
            print("Let's explore what's causing your feelings of embarrassment and work towards self-acceptance.")
            user_response = input("What situation or event triggered your feelings of embarrassment?")
            print("Acknowledging your feelings of embarrassment is the first step towards overcoming them.")
            print("Let's focus on self-compassion and reframing the situation in a more positive light.")

        elif feeling == 'Emotional Loss':
            print("Experiencing emotional loss can be deeply painful and challenging to navigate.")
            print("Let's talk about your feelings of loss and explore ways to honor and process your emotions.")
            user_response = input("What or who have you lost that's causing you emotional pain?")
            print("Your feelings of loss are valid, and it's important to allow yourself to grieve.")
            print(
                "Let's focus on self-care, seeking support from others, and finding healthy ways to cope with your emotions.")

        elif feeling == 'Emptiness':
            print("Feeling a sense of emptiness can leave you feeling disconnected and numb.")
            print(
                "Let's explore what's contributing to your feelings of emptiness and work towards finding fulfillment.")
            user_response = input("What do you think is causing your sense of emptiness?")
            print("Acknowledging your feelings of emptiness is the first step towards finding meaning and purpose.")
            print("Let's focus on activities and relationships that bring you joy and a sense of fulfillment.")

        elif feeling == 'Enraged':
            print(
                "Feeling enraged can be intense and overwhelming, but it's important to find healthy ways to manage it.")
            print("Let's talk about what's triggering your feelings of rage and explore coping strategies.")
            user_response = input("What situation or event sparked your feelings of rage?")
            print("Your feelings of rage are valid, but it's important to express them in constructive ways.")
            print("Let's focus on calming techniques, assertive communication, and finding outlets for your anger.")

        elif feeling == 'Envious':
            print("Experiencing envy can be uncomfortable, but it's a natural human emotion.")
            print("Let's explore what's triggering your feelings of envy and work towards cultivating gratitude.")
            user_response = input("What or who are you feeling envious of?")
            print("Acknowledging your feelings of envy is the first step towards overcoming them.")
            print("Let's focus on celebrating the successes of others and finding contentment in your own journey.")

        elif feeling == 'Excluded':
            print("Feeling excluded can be isolating and hurtful, but it's important to remember your worth.")
            print("Let's talk about what's making you feel excluded and explore ways to foster connection.")
            user_response = input("In what situations do you feel excluded?")
            print("Your feelings of exclusion are valid, and it's important to seek inclusion and belonging.")
            print("Let's focus on building supportive relationships and engaging in activities where you feel valued.")

        elif feeling == 'Exhausted':
            print(
                "Feeling exhausted can impact every aspect of your life, but there are ways to replenish your energy.")
            print("Let's explore what's draining your energy and work towards rejuvenation.")
            user_response = input("What factors do you think are contributing to your feelings of exhaustion?")
            print("Acknowledging your feelings of exhaustion is the first step towards prioritizing self-care.")
            print("Let's focus on restorative activities, setting boundaries, and finding balance in your life.")

        elif feeling == 'Existential Dread':
            print("Experiencing existential dread can be unsettling, but it's a common part of the human experience.")
            print(
                "Let's talk about what's triggering your feelings of existential dread and explore ways to find meaning.")
            user_response = input("What aspects of life are causing you existential dread?")
            print("Acknowledging your feelings of dread is the first step towards finding existential fulfillment.")
            print("Let's focus on existential exploration, self-reflection, and embracing uncertainty.")

        elif feeling == 'External Approval':
            print("Seeking external approval can be exhausting and unsustainable in the long run.")
            print("Let's explore your relationship with external validation and work towards self-acceptance.")
            user_response = input("In what areas of your life do you feel pressure to seek external approval?")
            print(
                "Your worth isn't defined by external validation. Let's focus on cultivating self-worth and authenticity.")
            print(
                "Let's explore activities and relationships that align with your values and bring you genuine fulfillment.")
        elif feeling == 'Fatigue':
            print("Feeling fatigued can be draining, but it's important to prioritize self-care and rest.")
            print("Let's explore what's contributing to your fatigue and work towards replenishing your energy.")
            user_response = input("What factors do you think are causing your feelings of fatigue?")
            print("Acknowledging your feelings of fatigue is the first step towards prioritizing your well-being.")
            print("Let's focus on restorative activities, setting boundaries, and finding balance in your life.")

        elif feeling == 'Fear':
            print("Feeling fear is a natural response to perceived threats, but it's important to address it.")
            print("Let's talk about what's triggering your feelings of fear and explore coping strategies.")
            user_response = input("What specific situations or outcomes are you afraid of?")
            print("Acknowledging your feelings of fear is the first step towards overcoming them.")
            print(
                "Let's focus on building resilience, challenging irrational thoughts, and practicing self-compassion.")

        elif feeling == 'Fear of Change':
            print("Fear of change is common, but it's also an opportunity for growth and transformation.")
            print("Let's explore what changes are causing you anxiety and work towards embracing uncertainty.")
            user_response = input("What changes in your life are you afraid of?")
            print("Change can be uncomfortable, but it also brings new possibilities and opportunities.")
            print("Let's focus on reframing change as a positive force for growth and adaptation.")

        elif feeling == 'Fear of Conflict':
            print("Feeling afraid of conflict is understandable, but it's important to address underlying issues.")
            print(
                "Let's talk about what conflicts are triggering your fear and explore constructive ways to address them.")
            user_response = input("What specific conflicts or disagreements are you afraid of?")
            print(
                "Avoiding conflict can lead to resentment and misunderstanding. Let's focus on assertive communication.")
            print(
                "Remember, addressing conflicts openly and honestly can lead to greater understanding and resolution.")

        elif feeling == 'Fear of Consequences':
            print("Fear of consequences can be paralyzing, but it's important to confront your fears.")
            print("Let's talk about what consequences are worrying you and explore proactive solutions.")
            user_response = input("What potential outcomes are you afraid of?")
            print("Acknowledging your fears is the first step towards taking control of your actions and decisions.")
            print(
                "Let's focus on problem-solving, risk assessment, and developing resilience to face potential challenges.")

        elif feeling == 'Fear of Failure':
            print("Feeling afraid of failure is common, but it's important to reframe it as a learning opportunity.")
            print("Let's explore what specific tasks or goals are triggering your fear and work towards overcoming it.")
            user_response = input("What outcomes are you afraid of failing at?")
            print(
                "Failure is not a reflection of your worth. Let's focus on embracing challenges and learning from setbacks.")
            print("Remember, every failure brings you one step closer to success.")

        elif feeling == 'Fear of Judgment':
            print("Feeling afraid of judgment is natural, but it's important to prioritize self-acceptance.")
            print(
                "Let's talk about what specific situations or people are triggering your fear and work towards overcoming it.")
            user_response = input("Who or what situations are you afraid of being judged by?")
            print(
                "Acknowledging your fear of judgment is the first step towards building self-confidence and resilience.")
            print("Let's focus on self-compassion, authenticity, and surrounding yourself with supportive individuals.")

        elif feeling == 'Fear of Mistakes':
            print("Feeling afraid of making mistakes is common, but it's important to embrace imperfection.")
            print(
                "Let's explore what specific tasks or decisions are triggering your fear and work towards overcoming it.")
            user_response = input("What mistakes are you afraid of making?")
            print("Mistakes are opportunities for growth and learning. Let's focus on resilience and self-compassion.")
            print("Remember, no one is perfect, and it's okay to make mistakes along the way.")
        elif feeling == 'Fear of Personal Failure':
            print(
                "Feeling afraid of personal failure can be daunting, but it's important to recognize your capabilities.")
            print(
                "Let's explore what specific goals or endeavors are triggering your fear and work towards overcoming it.")
            user_response = input("What personal goals or aspirations are you afraid of failing at?")
            print("Acknowledging your fear of personal failure is the first step towards building self-confidence.")
            print("Let's focus on setting realistic goals, celebrating progress, and embracing a growth mindset.")

        elif feeling == 'Fear of Public Speaking':
            print(
                "Feeling afraid of public speaking is common, but it's also an opportunity for growth and development.")
            print(
                "Let's talk about what specific aspects of public speaking are triggering your fear and work towards overcoming it.")
            user_response = input("What situations or events involving public speaking are you afraid of?")
            print("Public speaking is a skill that can be developed with practice and preparation.")
            print(
                "Let's focus on building confidence, refining communication skills, and managing performance anxiety.")

        elif feeling == 'Fear of Rejection':
            print("Feeling afraid of rejection is natural, but it's important to recognize your worth and resilience.")
            print(
                "Let's explore what specific situations or relationships are triggering your fear and work towards overcoming it.")
            user_response = input("What potential rejections are you afraid of experiencing?")
            print(
                "Rejection is not a reflection of your value as a person. Let's focus on self-acceptance and resilience.")
            print("Remember, rejection can lead to new opportunities and personal growth.")

        elif feeling == 'Fear of Social Judgment':
            print(
                "Feeling afraid of social judgment can be isolating, but it's important to prioritize self-compassion.")
            print(
                "Let's talk about what specific social situations or interactions are triggering your fear and work towards overcoming it.")
            user_response = input("What social situations or groups are you afraid of being judged by?")
            print("Acknowledging your fear of social judgment is the first step towards building self-confidence.")
            print("Let's focus on authenticity, assertiveness, and surrounding yourself with supportive individuals.")

        elif feeling == 'Fear of the Unknown':
            print("Feeling afraid of the unknown is natural, but it's also an opportunity for curiosity and growth.")
            print("Let's explore what specific uncertainties are triggering your fear and work towards embracing it.")
            user_response = input("What aspects of the unknown are you afraid of?")
            print("Uncertainty is a part of life, and it can lead to new experiences and opportunities.")
            print("Let's focus on cultivating resilience, embracing change, and finding comfort in uncertainty.")

        elif feeling == 'Frustration':
            print(
                "Feeling frustrated is common, but it's important to address underlying issues and find constructive solutions.")
            print(
                "Let's talk about what specific challenges or obstacles are triggering your frustration and work towards overcoming it.")
            user_response = input("What situations or tasks are causing you frustration?")
            print("Acknowledging your feelings of frustration is the first step towards finding resolution.")
            print(
                "Let's focus on problem-solving, seeking support, and maintaining perspective during difficult times.")

        elif feeling == 'Grieving':
            print(
                "Feeling grief is a natural response to loss, but it's important to allow yourself to process your emotions.")
            print(
                "Let's talk about what specific losses or changes are triggering your feelings of grief and work towards healing.")
            user_response = input("What or who are you grieving the loss of?")
            print("Grieving is a journey, and it's important to honor your feelings and seek support when needed.")
            print("Let's focus on self-care, connection with others, and finding meaning in the midst of loss.")
        elif feeling == 'Guilty':
            print("Feeling guilty is a common reaction to believing we've done something wrong or hurtful.")
            print(
                "Let's explore what specific actions or events are triggering your feelings of guilt and work towards self-forgiveness.")
            user_response = input("What actions or decisions are you feeling guilty about?")
            print("Acknowledging your feelings of guilt is the first step towards healing and making amends.")
            print(
                "Let's focus on learning from mistakes, making reparations where possible, and practicing self-compassion.")

        elif feeling == 'Haunted':
            print("Feeling haunted suggests lingering thoughts or memories that are causing distress.")
            print("Let's talk about what specific experiences or traumas are haunting you and work towards healing.")
            user_response = input("What memories or events are you finding difficult to move past?")
            print(
                "Acknowledging and confronting painful memories can be a challenging but necessary step towards healing.")
            print(
                "Let's focus on processing emotions, seeking support, and finding ways to create new, positive experiences.")

        elif feeling == 'Heartbroken':
            print("Feeling heartbroken can be overwhelming, but it's important to allow yourself to grieve and heal.")
            print(
                "Let's talk about what specific losses or disappointments are contributing to your heartbreak and work towards healing.")
            user_response = input("What or who are you grieving the loss of?")
            print("Acknowledging your feelings of heartbreak is the first step towards healing and finding closure.")
            print(
                "Let's focus on self-care, connection with supportive others, and honoring the depth of your emotions.")

        elif feeling == 'Hopeless':
            print(
                "Feeling hopeless can be paralyzing, but it's important to remember that hope can be found in unexpected places.")
            print(
                "Let's talk about what specific challenges or situations are contributing to your feelings of hopelessness and work towards finding solutions.")
            user_response = input("What aspects of your life are you feeling hopeless about?")
            print("Acknowledging your feelings of hopelessness is the first step towards finding hope and resilience.")
            print("Let's focus on problem-solving, seeking support, and finding small moments of joy or meaning.")

        elif feeling == 'Hunger':
            print("Feeling hungry can be a signal from your body that it needs nourishment.")
            print("Let's talk about your hunger and explore ways to meet your body's needs.")
            user_response = input("Are you physically hungry right now?")
            print("Listening to your body's hunger cues is important for overall health and well-being.")
            print("Let's focus on nourishing your body with balanced meals and snacks.")

        elif feeling == 'Hurt':
            print(
                "Feeling hurt can be a sign that your emotional boundaries have been crossed or that you've experienced pain.")
            print(
                "Let's explore what specific events or interactions are causing you to feel hurt and work towards healing.")
            user_response = input("What words or actions have caused you to feel hurt?")
            print("Acknowledging your feelings of hurt is the first step towards healing and setting boundaries.")
            print("Let's focus on self-care, expressing your emotions, and seeking support from trusted individuals.")
        elif feeling == 'Inadequacy':
            print("Feeling inadequate can stem from comparing yourself to others or setting unrealistic standards.")
            print(
                "Let's explore what specific areas of your life are making you feel inadequate and work on building self-esteem.")
            user_response = input("What aspects of your life do you feel you're falling short in? ")
            print("Recognizing your strengths and achievements is key to overcoming feelings of inadequacy.")
            print("Let's focus on practicing self-compassion, setting achievable goals, and celebrating your progress.")

        elif feeling == 'Inconvenienced':
            print("Feeling inconvenienced can be frustrating, especially when things don't go as planned.")
            print(
                "Let's talk about what's causing you to feel inconvenienced and explore ways to manage your frustrations.")
            user_response = input("What specific situation or event has inconvenienced you? ")
            print("Acknowledging your feelings of inconvenience is the first step towards finding solutions.")
            print(
                "Let's focus on adapting to change, finding opportunities for growth, and maintaining a positive outlook.")

        elif feeling == 'Indecisiveness':
            print("Feeling indecisive can make it challenging to make choices or take action.")
            print(
                "Let's explore what's contributing to your indecisiveness and work on building confidence in your decisions.")
            user_response = input("What specific decision are you struggling with? ")
            print("Understanding the factors influencing your decision-making process can help us find clarity.")
            print(
                "Let's focus on gathering information, weighing options, and trusting yourself to make the best choice for you.")

        elif feeling == 'Inner Critic':
            print("Experiencing your inner critic can involve harsh self-judgment and negative self-talk.")
            print("Let's talk about the critical thoughts you're having and work on cultivating self-compassion.")
            user_response = input("What specific thoughts or beliefs is your inner critic focusing on? ")
            print("Challenging your inner critic is a process of recognizing and reframing negative self-talk.")
            print(
                "Let's focus on practicing self-kindness, acknowledging your strengths, and replacing criticism with encouragement.")
        elif feeling == 'Impatient':
            print("Feeling impatient can be challenging, but it often arises when we want things to happen quickly.")
            print("Let's explore what's causing you to feel impatient and work on cultivating patience.")
            user_response = input("What specific situation or outcome are you feeling impatient about? ")
            print(
                "Understanding the source of your impatience can help us find strategies to manage it more effectively.")
            print(
                "Let's focus on practicing mindfulness, setting realistic expectations, and finding ways to stay present in the moment.")

        elif feeling == 'Imposter Syndrome':
            print("Experiencing imposter syndrome can make you doubt your abilities and accomplishments.")
            print(
                "Let's talk about what's triggering your feelings of inadequacy and work on building self-confidence.")
            user_response = input("What specific situations or thoughts are making you feel like an imposter? ")
            print("Acknowledging and challenging imposter syndrome is the first step towards recognizing your worth.")
            print(
                "Let's focus on celebrating your achievements, reframing negative thoughts, and seeking support from others.")
        elif feeling == 'Hurt':
            print("Feeling hurt can be painful, but it's important to address your emotions and find healing.")
            print("Let's talk about what has caused you to feel hurt and work on processing your feelings.")
            user_response = input("What has hurt you? ")
            print("Acknowledging your pain and allowing yourself to feel your emotions is an important step.")
            print(
                "Let's focus on self-compassion, seeking support from others, and finding healthy ways to cope with your hurt.")

        elif feeling == 'Impatient':
            print("Feeling impatient can be challenging, but it often arises when we want things to happen quickly.")
            print("Let's explore what's causing you to feel impatient and work on cultivating patience.")
            user_response = input("What specific situation or outcome are you feeling impatient about? ")
            print(
                "Understanding the source of your impatience can help us find strategies to manage it more effectively.")
            print(
                "Let's focus on practicing mindfulness, setting realistic expectations, and finding ways to stay present in the moment.")

        elif feeling == 'Imposter Syndrome':
            print("Experiencing imposter syndrome can make you doubt your abilities and accomplishments.")
            print(
                "Let's talk about what's triggering your feelings of inadequacy and work on building self-confidence.")
            user_response = input("What specific situations or thoughts are making you feel like an imposter? ")
            print("Acknowledging and challenging imposter syndrome is the first step towards recognizing your worth.")
            print(
                "Let's focus on celebrating your achievements, reframing negative thoughts, and seeking support from others.")

        elif feeling == 'Inadequacy':
            print("Feeling inadequate can stem from comparing yourself to others or setting unrealistic standards.")
            print(
                "Let's explore what specific areas of your life are making you feel inadequate and work on building self-esteem.")
            user_response = input("What aspects of your life do you feel you're falling short in? ")
            print("Recognizing your strengths and achievements is key to overcoming feelings of inadequacy.")
            print("Let's focus on practicing self-compassion, setting achievable goals, and celebrating your progress.")

        elif feeling == 'Inconvenienced':
            print("Feeling inconvenienced can be frustrating, especially when things don't go as planned.")
            print(
                "Let's talk about what's causing you to feel inconvenienced and explore ways to manage your frustrations.")
            user_response = input("What specific situation or event has inconvenienced you? ")
            print("Acknowledging your feelings of inconvenience is the first step towards finding solutions.")
            print(
                "Let's focus on adapting to change, finding opportunities for growth, and maintaining a positive outlook.")

        elif feeling == 'Indecisiveness':
            print("Feeling indecisive can make it challenging to make choices or take action.")
            print(
                "Let's explore what's contributing to your indecisiveness and work on building confidence in your decisions.")
            user_response = input("What specific decision are you struggling with? ")
            print("Understanding the factors influencing your decision-making process can help us find clarity.")
            print(
                "Let's focus on gathering information, weighing options, and trusting yourself to make the best choice for you.")

        elif feeling == 'Inner Critic':
            print("Experiencing your inner critic can involve harsh self-judgment and negative self-talk.")
            print("Let's talk about the critical thoughts you're having and work on cultivating self-compassion.")
            user_response = input("What specific thoughts or beliefs is your inner critic focusing on? ")
            print("Challenging your inner critic is a process of recognizing and reframing negative self-talk.")
            print(
                "Let's focus on practicing self-kindness, acknowledging your strengths, and replacing criticism with encouragement.")

        elif feeling == 'Insecure':
            print("Feeling insecure can affect your confidence and self-esteem, but it's possible to overcome.")
            print("Let's talk about what's making you feel insecure and work on building self-assurance.")
            user_response = input("What areas of your life are triggering your feelings of insecurity? ")
            print("Recognizing your worth and embracing your strengths is key to overcoming insecurity.")
            print("Let's focus on self-acceptance, challenging negative beliefs, and seeking support from others.")

        elif feeling == 'Insecurity':
            print(
                "Experiencing feelings of insecurity can be challenging, but it's important to address them with compassion.")
            print("Let's talk about what's making you feel insecure and work on building self-confidence.")
            user_response = input("What specific situations or thoughts are triggering your feelings of insecurity? ")
            print("Acknowledging your feelings of insecurity is the first step towards finding empowerment.")
            print(
                "Let's focus on practicing self-love, affirming your worth, and surrounding yourself with supportive people.")

        elif feeling == 'Irritability':
            print(
                "Feeling irritable can be a sign of underlying stress or discomfort, but it's possible to find relief.")
            print("Let's talk about what's causing you to feel irritable and explore ways to manage your emotions.")
            user_response = input("What situations or factors are contributing to your irritability? ")
            print("Understanding your triggers can help us find effective strategies for coping.")
            print(
                "Let's focus on stress management, self-care, and communication techniques to help you feel more at ease.")
        elif feeling == 'Isolation':
            print("Feeling isolated can be challenging, but it's important to remember that you're not alone.")
            print("Let's talk about what's causing you to feel isolated and explore ways to connect with others.")
            user_response = input("What factors or circumstances are contributing to your sense of isolation? ")
            print("Acknowledging your feelings of isolation is the first step towards seeking connection.")
            print(
                "Let's focus on reaching out to supportive individuals, joining communities, and engaging in activities that bring you joy.")

        elif feeling == 'Jealousy':
            print(
                "Experiencing feelings of jealousy can be uncomfortable, but it's important to address them with compassion.")
            print("Let's talk about what's triggering your jealousy and work on cultivating gratitude.")
            user_response = input("What specific situations or thoughts are making you feel jealous? ")
            print("Understanding the root of your jealousy can help us find ways to overcome it.")
            print(
                "Let's focus on practicing self-awareness, celebrating your own accomplishments, and fostering positive relationships.")

        elif feeling == 'Lack of Assertiveness':
            print(
                "Struggling with a lack of assertiveness can impact your ability to communicate your needs and boundaries.")
            print(
                "Let's talk about what's making it difficult for you to assert yourself and work on building confidence.")
            user_response = input("In what situations do you find it challenging to assert yourself? ")
            print("Recognizing your value and setting boundaries is essential for your well-being.")
            print("Let's focus on assertiveness training, role-playing scenarios, and practicing self-advocacy.")

        elif feeling == 'Lack of Motivation':
            print("Feeling unmotivated can be frustrating, but it's possible to rediscover your drive and passion.")
            print("Let's talk about what's sapping your motivation and work on finding inspiration.")
            user_response = input("What tasks or goals do you find particularly challenging to get started on? ")
            print("Identifying your values and interests can help reignite your sense of purpose.")
            print(
                "Let's focus on setting realistic goals, breaking tasks into smaller steps, and finding sources of inspiration.")

        elif feeling == 'Loneliness':
            print(
                "Feeling lonely can be difficult, but it's important to remember that there are people who care about you.")
            print("Let's talk about what's contributing to your loneliness and explore ways to connect with others.")
            user_response = input("When do you feel most lonely? ")
            print("Acknowledging your feelings of loneliness is the first step towards seeking companionship.")
            print(
                "Let's focus on reaching out to friends or family, joining social groups, and engaging in activities that foster connection.")

        elif feeling == 'Overcommitment':
            print(
                "Struggling with overcommitment can lead to feelings of overwhelm and burnout, but it's possible to find balance.")
            print("Let's talk about your current commitments and work on setting boundaries.")
            user_response = input("What obligations or responsibilities are causing you to feel overcommitted? ")
            print("Recognizing your limits and prioritizing self-care is essential for your well-being.")
            print("Let's focus on practicing time management, saying 'no' when necessary, and delegating tasks.")

        elif feeling == 'Overthinking':
            print(
                "Overthinking can lead to analysis paralysis and increased anxiety, but it's possible to quiet the mind.")
            print("Let's talk about what's fueling your overthinking and work on practicing mindfulness.")
            user_response = input("What thoughts or situations tend to trigger your overthinking? ")
            print("Learning to let go of rumination and focus on the present moment can help ease your mind.")
            print("Let's focus on relaxation techniques, grounding exercises, and redirecting your thoughts.")

        elif feeling == 'Overwhelm':
            print(
                "Feeling overwhelmed can make it difficult to focus and prioritize, but there are strategies to help you regain control.")
            print(
                "Let's talk about what's contributing to your overwhelm and work on breaking tasks into manageable steps.")
            user_response = input("What specific responsibilities or situations are overwhelming you? ")
            print("Recognizing your stressors and taking proactive steps to address them is key.")
            print("Let's focus on time management, setting boundaries, and seeking support when needed.")

        elif feeling == 'Paralyzed':
            print(
                "Feeling paralyzed by indecision or fear can be immobilizing, but it's possible to regain your sense of agency.")
            print("Let's talk about what's holding you back and work on breaking down barriers.")
            user_response = input("What decisions or actions do you feel unable to make or take? ")
            print("Identifying the underlying fears or uncertainties can help us move forward.")
            print("Let's focus on setting achievable goals, taking small steps, and building momentum.")

        elif feeling == 'Perfectionism':
            print(
                "Striving for perfection can lead to unrealistic expectations and increased stress, but it's possible to embrace imperfection.")
            print("Let's talk about your perfectionist tendencies and work on cultivating self-compassion.")
            user_response = input("In what areas of your life do you feel the pressure to be perfect? ")
            print("Recognizing that perfection is unattainable can help alleviate the pressure you feel.")
            print(
                "Let's focus on setting realistic standards, embracing mistakes as opportunities for growth, and practicing self-acceptance.")
        elif feeling == 'Pressured':
            print(
                "Feeling pressured can be overwhelming, but it's important to remember that you have the power to set boundaries.")
            print(
                "Let's talk about what's causing you to feel pressured and work on finding ways to prioritize your well-being.")
            user_response = input("What obligations or expectations are making you feel pressured? ")
            print("Recognizing your limits and advocating for yourself is essential for managing pressure.")
            print("Let's focus on assertiveness, time management, and delegating tasks when possible.")

        elif feeling == 'Procrastination':
            print(
                "Struggling with procrastination can lead to increased stress and missed opportunities, but it's possible to break the cycle.")
            print(
                "Let's talk about what's contributing to your procrastination and work on developing strategies for time management.")
            user_response = input("What tasks or projects do you find yourself putting off? ")
            print("Understanding the underlying reasons for your procrastination can help us address it effectively.")
            print(
                "Let's focus on setting realistic goals, breaking tasks into smaller steps, and creating a supportive environment.")

        elif feeling == 'Purposelessness':
            print(
                "Feeling a lack of purpose can be disheartening, but it's possible to rediscover meaning and direction in your life.")
            print(
                "Let's talk about what's causing you to feel purposeless and explore ways to reconnect with your values.")
            user_response = input("What aspects of your life do you feel are lacking meaning or purpose? ")
            print(
                "Identifying activities or pursuits that align with your values can help reignite your sense of purpose.")
            print(
                "Let's focus on setting meaningful goals, exploring new interests, and finding fulfillment in everyday moments.")

        elif feeling == 'Regret':
            print(
                "Experiencing regret over past decisions or actions can weigh heavily on your mind, but it's possible to find peace.")
            print("Let's talk about what you're regretting and work on practicing self-forgiveness.")
            user_response = input("What specific choices or events are you regretting? ")
            print("Acknowledging your regrets is the first step towards learning from them and moving forward.")
            print("Let's focus on acceptance, learning from mistakes, and focusing on the present moment.")

        elif feeling == 'Repulsed':
            print(
                "Feeling repulsed by something or someone can be distressing, but it's important to explore the underlying reasons.")
            print(
                "Let's talk about what's triggering your feelings of repulsion and work on understanding your boundaries.")
            user_response = input("What specific situations or behaviors are causing you to feel repulsed? ")
            print(
                "Identifying your triggers and boundaries can help you navigate challenging situations more effectively.")
            print("Let's focus on assertiveness, self-care, and creating a supportive network.")

        elif feeling == 'Restless':
            print(
                "Feeling restless can indicate inner turmoil or a desire for change, but it's possible to find peace and direction.")
            print("Let's talk about what's contributing to your restlessness and explore ways to channel your energy.")
            user_response = input("What thoughts or feelings are making you feel restless? ")
            print("Understanding the root of your restlessness can help us identify areas for growth and fulfillment.")
            print("Let's focus on mindfulness, exploring new opportunities, and embracing change.")

        elif feeling == 'Sad':
            print(
                "Feeling sad is a natural response to challenging circumstances, but it's important to address your emotions with care.")
            print(
                "Let's talk about what's causing you to feel sad and work on coping strategies for emotional well-being.")
            user_response = input("What thoughts or events are contributing to your sadness? ")
            print("Acknowledging your feelings of sadness is the first step towards healing and resilience.")
            print("Let's focus on self-compassion, seeking support, and engaging in activities that bring you comfort.")

        elif feeling == 'Scared':
            print("Feeling scared or fearful can be distressing, but it's possible to develop resilience and courage.")
            print("Let's talk about what's triggering your fear and work on strategies to help you feel safe.")
            user_response = input("What specific situations or thoughts are making you feel scared? ")
            print("Understanding the root of your fear can help us address it with compassion and clarity.")
            print("Let's focus on relaxation techniques, positive affirmations, and gradual exposure to your fears.")

        elif feeling == 'Self-Care Guilt':
            print(
                "Experiencing guilt over practicing self-care is common, but it's important to prioritize your well-being.")
            print(
                "Let's talk about what's causing you to feel guilty and work on reframing your perspective on self-care.")
            user_response = input("What thoughts or beliefs are contributing to your self-care guilt? ")
            print("Recognizing that self-care is essential for your overall health and happiness is the first step.")
            print(
                "Let's focus on self-compassion, setting boundaries, and finding balance in caring for yourself and others.")

        elif feeling == 'Shattered':
            print("Feeling shattered or broken can be overwhelming, but it's possible to find healing and strength.")
            print("Let's talk about what you're going through and explore ways to rebuild your sense of self.")
            user_response = input("What specific events or circumstances have left you feeling shattered? ")
            print("Acknowledging your pain and seeking support is an important part of the healing process.")
            print("Let's focus on self-care, resilience-building, and finding sources of hope and inspiration.")

        elif feeling == 'Shocked':
            print(
                "Experiencing shock or disbelief can be disorienting, but it's possible to find stability and understanding.")
            print("Let's talk about what's causing you to feel shocked and work on processing your emotions.")
            user_response = input("What thoughts or events have left you feeling shocked? ")
            print(
                "Processing your feelings and seeking support from others can help you navigate this challenging time.")
            print("Let's focus on self-compassion, grounding techniques, and creating a sense of safety.")

        elif feeling == 'Social Anxiety':
            print(
                "Struggling with social anxiety can make it difficult to engage with others, but it's possible to build confidence.")
            print(
                "Let's talk about what's triggering your social anxiety and work on strategies to help you feel more at ease.")
            user_response = input("What specific social situations or thoughts are making you feel anxious? ")
            print("Understanding the root of your anxiety can help us develop personalized coping mechanisms.")
            print("Let's focus on gradual exposure, relaxation techniques, and challenging negative thought patterns.")
        elif feeling == 'Social Comparison':
            print(
                "Engaging in social comparison can lead to feelings of inadequacy or self-doubt, but it's important to remember that everyone's journey is unique.")
            print(
                "Let's talk about what's triggering your tendency to compare yourself to others and work on building self-esteem.")
            user_response = input("What thoughts or situations are prompting you to compare yourself to others? ")
            print(
                "Recognizing your individual strengths and accomplishments is key to overcoming the cycle of comparison.")
            print("Let's focus on self-acceptance, gratitude, and celebrating your own progress.")

        elif feeling == 'Stress':
            print(
                "Experiencing stress is a common response to life's challenges, but it's possible to develop healthy coping strategies.")
            print(
                "Let's talk about what's causing you to feel stressed and work on techniques to help you manage it more effectively.")
            user_response = input("What specific situations or thoughts are contributing to your stress? ")
            print(
                "Identifying your stressors and implementing stress-reduction techniques can help restore balance and resilience.")
            print("Let's focus on relaxation, time management, and seeking support when needed.")

        elif feeling == 'Suffocated':
            print(
                "Feeling suffocated can arise when you're overwhelmed by responsibilities or expectations, but it's possible to create space for yourself.")
            print("Let's talk about what's making you feel suffocated and explore ways to prioritize your well-being.")
            user_response = input("What obligations or pressures are making you feel suffocated? ")
            print(
                "Recognizing your limits and setting boundaries is essential for maintaining your mental and emotional health.")
            print("Let's focus on assertiveness, self-care, and finding moments of peace and solitude.")

        elif feeling == 'Surprised':
            print(
                "Experiencing surprise can evoke a range of emotions, from joy to confusion, but it's an opportunity for growth.")
            print("Let's talk about what has surprised you and explore the meaning or significance behind it.")
            user_response = input("What thoughts or events have taken you by surprise? ")
            print("Embracing surprise can lead to new insights and experiences that enrich your life.")
            print("Let's focus on curiosity, openness, and adapting to unexpected circumstances.")

        elif feeling == 'Suspicious':
            print(
                "Feeling suspicious or distrustful can indicate a need to protect yourself, but it's important to address underlying concerns.")
            print(
                "Let's talk about what's making you feel suspicious and work on strategies to help you feel more secure.")
            user_response = input("What specific behaviors or situations are triggering your feelings of suspicion? ")
            print(
                "Exploring your feelings and seeking clarity can help you navigate relationships and situations with greater confidence.")
            print("Let's focus on communication, boundary-setting, and building trust in yourself and others.")

        elif feeling == 'Tired':
            print(
                "Feeling tired or fatigued can be a sign that you need rest and rejuvenation, both physically and emotionally.")
            print("Let's talk about what's draining your energy and explore ways to recharge.")
            user_response = input("What aspects of your life are contributing to your feelings of tiredness? ")
            print(
                "Prioritizing self-care and setting boundaries can help you replenish your energy and prevent burnout.")
            print("Let's focus on relaxation, healthy habits, and finding balance in your daily routine.")

        elif feeling == 'Tormented':
            print(
                "Experiencing torment or inner turmoil can be distressing, but it's possible to find relief and healing.")
            print("Let's talk about what you're going through and work on strategies to ease your suffering.")
            user_response = input("What thoughts or emotions are tormenting you? ")
            print("Acknowledging your pain and seeking support is an important step towards healing.")
            print("Let's focus on self-compassion, acceptance, and finding sources of comfort and strength.")

        elif feeling == 'Traumatized':
            print(
                "Experiencing trauma can have a profound impact on your well-being, but it's possible to heal and recover.")
            print("Let's talk about what you've been through and explore resources for support and healing.")
            user_response = input("What specific events or experiences have left you feeling traumatized? ")
            print(
                "Processing your trauma with the help of a trained professional can support your journey towards healing.")
            print("Let's focus on self-care, trauma-informed therapy, and building a strong support network.")

        elif feeling == 'Trust Issues':
            print(
                "Struggling with trust issues can make it difficult to form meaningful connections, but it's possible to rebuild trust over time.")
            print(
                "Let's talk about what's contributing to your trust issues and work on strategies to help you feel more secure.")
            user_response = input("What past experiences or beliefs are affecting your ability to trust others? ")
            print(
                "Healing from trust issues involves self-reflection, communication, and setting realistic expectations.")
            print("Let's focus on vulnerability, boundaries, and building trust in yourself and others.")

        elif feeling == 'Unappreciated':
            print(
                "Feeling unappreciated can be disheartening, but it's important to recognize your own value and worth.")
            print(
                "Let's talk about what's making you feel unappreciated and explore ways to affirm your own contributions.")
            user_response = input("What specific situations or relationships are leaving you feeling unappreciated? ")
            print(
                "Acknowledging your worth and setting boundaries can help you cultivate a greater sense of self-respect.")
            print("Let's focus on self-validation, assertiveness, and surrounding yourself with supportive people.")

        elif feeling == 'Uncertain':
            print(
                "Feeling uncertain about the future or your decisions is common, but it's possible to find clarity and confidence.")
            print(
                "Let's talk about what's causing you to feel uncertain and work on strategies to help you navigate uncertainty.")
            user_response = input("What specific choices or situations are making you feel uncertain? ")
            print(
                "Exploring your values and priorities can guide you towards decisions that align with your authentic self.")
            print("Let's focus on self-trust, flexibility, and embracing the journey of discovery.")

        elif feeling == 'Uncomfortable':
            print("Feeling uncomfortable can indicate a need to explore boundaries or address underlying emotions.")
            print(
                "Let's talk about what's making you feel uncomfortable and work on strategies to help you feel more at ease.")
            user_response = input("What thoughts or situations are triggering your discomfort? ")
            print(
                "Acknowledging your feelings and seeking support can help you navigate discomfort with greater resilience.")
            print("Let's focus on self-awareness, communication, and creating a sense of safety.")

        elif feeling == 'Upset':
            print(
                "Feeling upset can stem from a variety of sources, but it's important to address your emotions with care and compassion.")
            print("Let's talk about what's upsetting you and explore ways to support your emotional well-being.")
            user_response = input("What thoughts or events are contributing to your feelings of upset? ")
            print(
                "Processing your emotions and seeking support from others can help you cope with challenging circumstances.")
            print("Let's focus on self-care, validation, and finding healthy outlets for expression.")

        elif feeling == 'Worried':
            print(
                "Experiencing worry or anxiety about the future is common, but it's possible to develop resilience and coping strategies.")
            print(
                "Let's talk about what's causing you to feel worried and work on techniques to help you manage your anxiety.")
            user_response = input("What specific thoughts or situations are making you feel worried? ")
            print(
                "Exploring your concerns and reframing negative thought patterns can help you approach uncertainty with greater calm.")
            print("Let's focus on mindfulness, problem-solving, and self-soothing techniques.")

    def apply_positive_cbt(self, feeling):
        if feeling == 'Happiness':
            print("Great to hear you're feeling happy! Let's explore ways to maintain and enhance this feeling.")
            # Guide the user to reflect on what contributes to their happiness
            print("What's something that brings you joy or makes you feel happy?")
            user_response = input()
            print("That's wonderful! It's important to cherish moments that bring us happiness.")
            # Encourage the user to practice gratitude and mindfulness
            print("You could also try practicing gratitude or mindfulness to further enhance your sense of happiness.")
        elif feeling == 'Gratitude':
            print("Practicing gratitude can be a powerful way to enhance your overall well-being.")
            # Encourage the user to reflect on things they're grateful for
            print("Is there something you're grateful for today?")
            user_response = input()
            print(
                "That's a beautiful thing to be grateful for! Taking time to appreciate the positives in life can bring a lot of joy.")
            # Guide the user to practice gratitude exercises regularly
            print("Consider making gratitude journaling a daily practice to cultivate a positive mindset.")
        # Add more conditions for other positive feelings and corresponding CBT strategies


    def apply_neutral_cbt(self, feeling):
        print("It seems you're feeling neutral. That's okay! Let's focus on maintaining balance and self-care.")
        # Encourage the user to engage in activities that promote well-being and self-care
        print("Is there an activity you find relaxing or enjoyable that you could do right now?")
        user_response = input()
        print("Taking time for self-care is important, even when we're feeling neutral.")
        # Guide the user to practice mindfulness or relaxation techniques
        print("You could also try practicing mindfulness or deep breathing exercises to help center yourself.")
        # Add general CBT strategies for maintaining emotional balance and well-being

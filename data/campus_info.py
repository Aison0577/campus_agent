"""
Step 1: The raw knowledge source.

This module holds ONE big string describing a (fictional) campus.
Later steps will:
  1. split this string into chunks     (rag/chunker.py)
  2. embed each chunk with Gemini      (rag/embedder.py)
  3. store the vectors in a database   (rag/vector_store.py)

Why a plain string? It keeps the first step dead simple. In a real system
this text could come from PDFs, web pages, or a CMS - but the pipeline
after this point would be exactly the same.

Formatting convention (it matters for chunking later):
  - Each topic starts with a "## " heading.
  - Topics are separated by a blank line.
  So a chunker can split on "## " and keep each topic together.
"""

CAMPUS_INFO = """
## About Northbridge Institute of Technology
Northbridge Institute of Technology (NIT) is a public university founded in 1962 in the city of Lakemont.
The campus covers 140 hectares on the northern shore of Lake Ardent. NIT has around 18,500 students:
14,000 undergraduates and 4,500 postgraduates, from more than 60 countries.
The university motto is "Build to Understand". The official colours are navy blue and amber,
and the mascot is an owl named Ember.
The current Vice-Chancellor is Professor Adaeze Okafor, appointed in 2021.

## Faculties and Departments
NIT has five faculties:
- Faculty of Engineering: Civil, Mechanical, Electrical and Electronic, Chemical, and Mechatronics Engineering.
- Faculty of Computing: Computer Science, Software Engineering, Data Science, and Cybersecurity.
- Faculty of Natural Sciences: Physics, Chemistry, Mathematics, and Biological Sciences.
- Faculty of Business and Management: Accounting, Finance, Marketing, and Entrepreneurship.
- Faculty of Environmental Design: Architecture, Urban Planning, and Industrial Design.
The Faculty of Computing is located in the Turing Building. The Faculty of Engineering occupies the
Ada Engineering Complex (blocks A to D). Natural Sciences is in the Curie Science Centre.
Business and Management is in the Mercer Hall. Environmental Design is in the Studio Block near the east gate.

## Academic Calendar
The academic year has two semesters and an optional summer term.
- First semester: mid-September to mid-December. Exams run in the last two weeks of December.
- Winter break: from the end of December to mid-January.
- Second semester: mid-January to early May. Exams run in the last two weeks of May.
- Summer term: June to early August, mainly for resits and short courses.
Course registration opens two weeks before each semester on the student portal and closes at the end of week two.
Late registration costs a fee of 50 units of local currency.
Reading week (no classes) happens in week 7 of each semester.

## Library
The main library is the Hollis Library, a five-floor building at the centre of campus.
Opening hours during semester: Monday to Friday 7:00 AM to midnight, Saturday 9:00 AM to 9:00 PM,
Sunday 10:00 AM to 10:00 PM. During exam periods the ground floor is open 24 hours a day.
During breaks the library closes at 6:00 PM on weekdays and is closed on weekends.
Undergraduates can borrow up to 10 books for 3 weeks. Postgraduates can borrow up to 25 books for 8 weeks.
Late returns are fined 0.50 units per book per day.
Group study rooms are on the 3rd floor and must be booked on the library website, up to 2 hours per day.
The 5th floor is a silent study zone. Printing costs 0.10 units per black-and-white page and 0.40 per colour page.

## Dining and Food
There are four dining options on campus:
- The Commons: the main dining hall, open 7:00 AM to 9:00 PM daily. Offers buffet meals, vegetarian and halal options.
- Lakeside Cafe: coffee, pastries and sandwiches, open 7:30 AM to 6:00 PM on weekdays.
- Turing Bytes: a small snack bar inside the Turing Building, open 8:00 AM to 8:00 PM on weekdays.
- Night Owl Kitchen: late-night food near the residence halls, open 6:00 PM to 2:00 AM every day.
Students in residence halls get a meal plan with 14 meals per week by default. Meal plans can be upgraded to
21 meals per week at the Housing Office. Unused meals do not carry over to the next week.

## Housing and Residence Halls
NIT has five residence halls:
- Ardent Hall: first-year undergraduates, shared double rooms.
- Pine Hall: first-year undergraduates, shared double rooms.
- Kepler Hall: returning undergraduates, single rooms with shared kitchens.
- Harbour Court: postgraduate apartments with private kitchens.
- Willow Residences: family housing for postgraduate students with children.
First-year students are guaranteed housing if they apply before July 1st.
Quiet hours in all halls are 11:00 PM to 7:00 AM on weekdays and midnight to 8:00 AM on weekends.
Guests may stay overnight for a maximum of 3 nights per month and must be signed in at the front desk.
The Housing Office is in the Student Services Centre, room 104, open Monday to Friday 9:00 AM to 5:00 PM.

## Transport and Parking
A free campus shuttle runs every 15 minutes from 7:00 AM to 11:00 PM on weekdays and every 30 minutes on weekends.
The shuttle has three stops: Main Gate, Hollis Library, and the Residence Halls loop.
City bus line 22 connects the Main Gate to Lakemont city centre in about 25 minutes.
Student parking permits cost 120 units per semester and are available from the Security Office.
Parking lots P1 and P2 are for students, P3 is for staff only. Bicycle racks are available outside every building,
and a free bike repair station is next to the Lakeside Cafe.

## Sports and Recreation
The Lakeshore Sports Centre has a gym, a 25-metre indoor pool, two basketball courts and a climbing wall.
It is open 6:00 AM to 10:00 PM on weekdays and 8:00 AM to 8:00 PM on weekends. Entry is free with a student ID.
Outdoor facilities include a football pitch, an athletics track, and four tennis courts.
The rowing club trains on Lake Ardent from April to October.
Intramural leagues for football, basketball and volleyball start in week 3 of each semester; sign up on the student portal.

## Student Clubs and Societies
There are more than 120 registered student clubs. Popular ones include:
- Robotics Society: builds robots for national competitions, meets Wednesdays at 6 PM in Ada Complex block C.
- AI and Machine Learning Club: weekly paper readings and a yearly hackathon, meets Thursdays at 5 PM in Turing Building room 210.
- Debate Union: meets Mondays at 7 PM in Mercer Hall.
- International Students Association: organises the Global Food Fair every March.
- Photography Club, Chess Club, Drama Society, and the Lakeside Choir.
Clubs Fair happens in week 1 of the first semester on the main lawn. New clubs need at least 10 members and a staff advisor.

## Annual Events
- Welcome Week: the week before the first semester starts, with orientation tours and a campus concert.
- NIT Hackathon: a 36-hour hackathon in November, hosted by the AI and Machine Learning Club in the Turing Building.
- Global Food Fair: in March, on the main lawn.
- Founders Day: April 12th, celebrating the founding of the university, classes are cancelled in the afternoon.
- Spring Regatta: rowing competition on Lake Ardent in early May.
- Graduation: held in the last week of June in the Okafor Auditorium.

## Health and Wellbeing
The Campus Health Clinic is in the Student Services Centre, ground floor. It is open Monday to Friday
8:00 AM to 6:00 PM. Appointments can be booked online or by phone at extension 4400.
Free counselling sessions are available; students can book up to 8 sessions per semester.
A 24/7 mental health support line is available at extension 4411.
After hours, the nearest hospital is Lakemont General Hospital, 4 km from the Main Gate.

## Safety and Emergency
Campus Security operates 24 hours a day from the Security Office next to the Main Gate.
Emergency number on campus: extension 9999. From a mobile phone, call the campus emergency line.
Blue emergency phones are placed along all main walkways and in every parking lot.
A free Safe Walk service will escort students anywhere on campus between 8:00 PM and 3:00 AM; call extension 9911.
Fire drills are held once per semester in every building. Lost and found is handled by the Security Office.

## IT Services and Wi-Fi
The campus Wi-Fi network is called "NIT-Secure" and uses your student ID and portal password.
A guest network "NIT-Guest" is available for visitors, with a 4-hour session limit.
Every student has 100 GB of cloud storage and a university email address.
The IT Help Desk is on the ground floor of the Hollis Library, open Monday to Friday 8:00 AM to 8:00 PM.
Computer labs in the Turing Building are open 24/7 with a student ID card. Software licences for coding tools
and office suites are free for students through the IT portal.

## Fees and Financial Aid
Tuition for local undergraduates is 3,200 units per year. International undergraduates pay 9,800 units per year.
Postgraduate tuition ranges from 4,500 to 12,000 units depending on the programme.
Fees can be paid in two instalments: the first by September 30th and the second by February 15th.
A late payment fee of 5% applies after each deadline.
Merit scholarships cover up to 50% of tuition for students with excellent grades.
Need-based bursaries are available; applications open in August through the Financial Aid Office,
Student Services Centre room 110.

## Key Contacts
- Admissions Office: admissions@nit.example.edu, extension 1000.
- Registrar (transcripts, enrolment letters): registrar@nit.example.edu, extension 1100.
- Housing Office: housing@nit.example.edu, extension 1200.
- Financial Aid Office: finaid@nit.example.edu, extension 1300.
- IT Help Desk: helpdesk@nit.example.edu, extension 2000.
- Campus Security: extension 9999 (emergency), extension 9900 (non-emergency).
- Main switchboard: +000 555 0100.
"""


if __name__ == "__main__":
    # Quick sanity check: run `python -m data.campus_info` from the repo root.
    sections = [s for s in CAMPUS_INFO.split("## ") if s.strip()]
    print(f"Characters : {len(CAMPUS_INFO):,}")
    print(f"Words      : {len(CAMPUS_INFO.split()):,}")
    print(f"Sections   : {len(sections)}")
    for s in sections:
        print(f"  - {s.splitlines()[0]}")

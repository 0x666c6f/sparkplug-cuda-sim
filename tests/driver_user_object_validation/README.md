Standalone Driver user-object create, retain and release preserve caller
context. Refused creation leaves its output intact; zero and oversized
retain/release counts do not consume references. An initial count of
INT_MAX+1 can be released in two legal steps. The probe waits for
destructor completion without comparing timing or reusing retired handles.

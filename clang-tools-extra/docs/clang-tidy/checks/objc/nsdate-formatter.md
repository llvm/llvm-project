```{title} clang-tidy - objc-nsdate-formatter
```

# objc-nsdate-formatter

When `NSDateFormatter` is used to convert an `NSDate` type to a `String`
type, the user can specify a custom format string. Certain format specifiers
are undesirable despite being legal.
See <http://www.unicode.org/reports/tr35/tr35-dates.html#Date_Format_Patterns>
for all legal date patterns.

The check warns about the following patterns. All examples use
`29 December 2014` as the input date.

1. `yyyy` + `ww`: Calendar year with a week of a week year (unless `YYYY` is
   also specified).

   | Format string          | Output                 | Explanation                       |
   | ---------------------- | ---------------------- | --------------------------------- |
   | `yyyy-ww`              | `2014-01`              | It is not the first week of 2014. |
   | `dd-MM-yyyy (ww-YYYY)` | `29-12-2014 (01-2015)` | Correct.                          |

2. `F` without `ee`/`EE`: Numeric day of week in a month without the day
   of the week.

   | Format string | Output | Explanation                |
   | ------------- | ------ | -------------------------- |
   | `F-MM`        | `5-12` | Reads as “5th ___ of Dec”. |

3. `F` without `MM`: Numeric day of week in a month without the month.

   | Format string | Output  | Explanation                |
   | ------------- | ------- | -------------------------- |
   | `F-EE`        | `5-Mon` | Reads as “5th Mon of ___”. |

4. `WW` without `MM`: Week of the month without the month.

   | Format string | Output    | Explanation                 |
   | ------------- | --------- | --------------------------- |
   | `WW-yyyy`     | `05-2014` | Reads as “5th week of ___”. |

5. `YYYY` + `QQ`: Week year with a quarter of a calendar year (unless `yyyy`
   is also specified).

   | Format string       | Output              | Explanation                           |
   | ------------------- | ------------------- | ------------------------------------- |
   | `YYYY-QQ`           | `2015-04`           | It is not the fourth quarter of 2015. |
   | `ww-YYYY (QQ-yyyy)` | `01-2015 (04-2014)` | Correct.                              |

6. `YYYY` + `MM`: Week year with a month of a calendar year (unless `yyyy`
   is also specified).

   | Format string       | Output              | Explanation                       |
   | ------------------- | ------------------- | --------------------------------- |
   | `YYYY-MM`           | `2015-12`           | It is not the 12th month of 2015. |
   | `ww-YYYY (MM-yyyy)` | `01-2015 (12-2014)` | Correct.                          |

7. `YYYY` + `DD`: Week year with a day of a calendar year (unless `yyyy`
   is also specified).

   | Format string       | Output               | Explanation                      |
   | ------------------- | -------------------- | -------------------------------- |
   | `YYYY-DD`           | `2015-363`           | It is not the 363rd day of 2015. |
   | `ww-YYYY (DD-yyyy)` | `01-2015 (363-2014)` | Correct.                         |

8. `YYYY` + `WW`: Week year with a week of a calendar year (unless `yyyy`
   is also specified).

   | Format string          | Output                 | Explanation                       |
   | ---------------------- | ---------------------- | --------------------------------- |
   | `YYYY-WW`              | `2015-05`              | It is not the fifth week of 2015. |
   | `ww-YYYY (WW-MM-yyyy)` | `01-2015 (05-12-2014)` | Correct.                          |

9. `YYYY` + `F`: Week year with a day of week in a calendar month
   (unless `yyyy` is also specified).

   | Format string            | Output                    | Explanation                                 |
   | ------------------------ | ------------------------- | ------------------------------------------- |
   | `YYYY-ww-F-EE`           | `2015-01-5-Mon`           | It is not the fifth Monday of January 2015. |
   | `ww-YYYY (F-EE-MM-yyyy)` | `01-2015 (5-Mon-12-2014)` | Correct.                                    |

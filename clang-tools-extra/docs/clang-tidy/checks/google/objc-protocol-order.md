```{title} clang-tidy - google-objc-protocol-order
```

# google-objc-protocol-order

Finds Objective-C `@interface`, category/extension, and `@protocol`
declarations whose referenced protocol lists are not sorted alphabetically, and
reorders them.

## Example

```objc
// Before:
@interface MyViewController : UIViewController <UITextFieldDelegate, UITableViewDelegate>
@end

// After:
@interface MyViewController : UIViewController <UITableViewDelegate, UITextFieldDelegate>
@end
```

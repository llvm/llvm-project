# LLVM Admin Policy

# GitHub

[GitHub role permissions](https://docs.github.com/en/organizations/managing-peoples-access-to-your-organization-with-roles/roles-in-an-organization#permissions-for-organization-roles)

### [Owner Role](https://docs.github.com/en/organizations/managing-peoples-access-to-your-organization-with-roles/roles-in-an-organization#organization-owners)

* Have admin privileges for the llvm GitHub organization and admin privileges for all the repositories.  
* Only role that can add new members to the organization which by extension means they are the only people that can grant commit access and grant voting rights.  
* Proposal:  
  * Even though users with the owner role have full access to the entire LLVM GitHub organization, only LLVM Foundation employees are allowed to modify the billing information, and owners should not go searching for confidential information (e.g. in private repositories or banned user lists) that is not relevant to them.  
  * Allowed actions:  
    * Grant commit access.  
    * Revoke commit access.  
    * Block spam.  
    * Create new repositories (requires an RFC on Discourse)  
    * Configuring new GitHub Action runners.  
    * The list of allowed actions should be continuously reviewed and updated to account for changes in the project.  
  * Maximum 6, minimum 3  
    * 1 LLVM Foundation Representative  
    * 1 Member of the Infrastructure Area Team.  
    * 1-4 other community members (these can also be Infrastructure Area Team members, LLVM Foundation staff members, or directors).  
  * Other than the LLVM Foundation staff member, the Infrastructure Area Team will be responsible for adding or removing GitHub owners.  
  * Owners should be long-standing, trusted members of the community with a substantial history of project involvement.  
  * Owners should be willing and able to carry out admin tasks like granting commit access, creating new repos, etc. on a regular basis.  
  * Infrastructure Area Team will review new candidates and should conduct a review at least once per year of the people currently in the Owner role and decide if there need to be some changes made.


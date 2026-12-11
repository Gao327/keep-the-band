import Foundation

enum AppLanguage: String, CaseIterable {
    case system
    case english = "en"
    case simplifiedChinese = "zh-Hans"
}

enum L10n {
    private static let preferenceKey = "InterfaceLanguage"
    private static let lock = NSLock()
    private static var defaults = UserDefaults.standard

    static var preference: AppLanguage {
        get {
            lock.withLock {
                defaults.string(forKey: preferenceKey).flatMap(AppLanguage.init(rawValue:)) ?? .system
            }
        }
        set {
            lock.withLock {
                if newValue == .system {
                    defaults.removeObject(forKey: preferenceKey)
                } else {
                    defaults.set(newValue.rawValue, forKey: preferenceKey)
                }
            }
        }
    }

    static func useTemporaryPreferencesForTesting(_ testDefaults: UserDefaults) {
        lock.withLock { defaults = testDefaults }
    }

    private static let bundles: [AppLanguage: Bundle] = {
        var result: [AppLanguage: Bundle] = [:]
        for language in [AppLanguage.english, .simplifiedChinese] {
            if let url = Bundle.main.url(forResource: language.rawValue, withExtension: "lproj") {
                result[language] = Bundle(url: url)
            }
        }
        return result
    }()

    static func text(_ key: String) -> String { render(key, arguments: []) }

    static func format(_ key: String, _ args: CVarArg...) -> String {
        render(key, arguments: args)
    }

    fileprivate static func render(_ key: String, arguments: [CVarArg]) -> String {
        let choice = preference
        let language: AppLanguage
        if choice == .system {
            let preferred = Bundle.main.preferredLocalizations.first ?? "en"
            language = preferred.hasPrefix("zh") ? .simplifiedChinese : .english
        } else {
            language = choice
        }
        let table = key.hasPrefix("error.") ? "Errors" : "UI"
        let localized = bundles[language]?.localizedString(forKey: key, value: key, table: table)
        let template: String
        if let localized, localized != key {
            template = localized
        } else {
            template = bundles[.english]?.localizedString(forKey: key, value: key, table: table) ?? key
        }
        guard !arguments.isEmpty else { return template }
        return String(format: template, locale: Locale(identifier: language.rawValue), arguments: arguments)
    }
}

/// Retain the key and arguments so that a visible fault can change language with the window.
struct AppTextError: LocalizedError {
    private let key: String
    private let arguments: [CVarArg]

    init(_ key: String, _ args: CVarArg...) {
        self.key = key
        self.arguments = args
    }

    var errorDescription: String? { L10n.render(key, arguments: arguments) }
}
